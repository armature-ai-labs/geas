//! Feetech STS3215 serial bus servos: the SO-101's motors, 1 Mbps half-duplex on one USB adapter per arm.
//!
//! Packets follow SO101-Studio's `hardware/feetech_protocol.py` (Apache-2.0, Armature AI Labs) byte for byte, checked
//! by the tests below against frames that module produced. One deliberate difference: the zero-point offset (0x1F)
//! is sign-magnitude with bit 11 as the sign, as LeRobot and the STS3215 firmware use it; the Python module wrote a
//! two's-complement 16-bit value, which the servo reads as a large wrong offset for negative numbers.
//!
//! [`Servos`] talks to a [`Bus`]: a serial port in the app, or [`FakeBus`], a simulated arm for tests and for using
//! the app with no arm plugged in.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// Instructions.
pub mod inst {
    pub const PING: u8 = 0x01;
    pub const READ: u8 = 0x02;
    pub const WRITE: u8 = 0x03;
    pub const SYNC_READ: u8 = 0x82;
    pub const SYNC_WRITE: u8 = 0x83;
}

/// Control table addresses (STS3215).
pub mod addr {
    pub const ID: u8 = 0x05;
    pub const MIN_ANGLE: u8 = 0x09;
    pub const MAX_ANGLE: u8 = 0x0B;
    pub const TORQUE_LIMIT: u8 = 0x10;
    pub const OFFSET: u8 = 0x1F;
    pub const MODE: u8 = 0x21;
    pub const TORQUE_ENABLE: u8 = 0x28;
    pub const ACCELERATION: u8 = 0x29;
    pub const GOAL_POSITION: u8 = 0x2A;
    pub const GOAL_SPEED: u8 = 0x2E;
    pub const LOCK: u8 = 0x37;
    pub const PRESENT_POSITION: u8 = 0x38;
    pub const PRESENT_SPEED: u8 = 0x3A;
    pub const PRESENT_LOAD: u8 = 0x3C;
    pub const PRESENT_VOLTAGE: u8 = 0x3E;
    pub const PRESENT_TEMPERATURE: u8 = 0x3F;
    pub const MOVING: u8 = 0x42;
    pub const PRESENT_CURRENT: u8 = 0x45;
}

/// Writes to every servo on the bus; no servo answers.
pub const BROADCAST: u8 = 0xFE;
/// Positions are 12-bit: one turn is 4096 ticks.
pub const TICKS_PER_TURN: u16 = 4096;

#[derive(Debug, thiserror::Error)]
pub enum FeetechError {
    #[error("serial port: {0}")]
    Io(#[from] std::io::Error),
    #[error("servo {0} did not answer")]
    NoAnswer(u8),
    #[error("servo {id} reported error flags {flags:#04x}")]
    Servo { id: u8, flags: u8 },
    #[error("servo {0} sent a reply that does not fit the request")]
    Garbled(u8),
    #[error("no confirmation of the torque change from servo {}", .0.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "))]
    Torque(Vec<u8>),
}

pub type Result<T> = std::result::Result<T, FeetechError>;

pub fn checksum(body: &[u8]) -> u8 {
    !body.iter().fold(0u8, |a, b| a.wrapping_add(*b))
}

/// `FF FF id len inst params.. checksum`, len = params + 2.
pub fn packet(id: u8, instruction: u8, params: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(params.len() + 6);
    p.extend_from_slice(&[0xFF, 0xFF, id, params.len() as u8 + 2, instruction]);
    p.extend_from_slice(params);
    p.push(checksum(&p[2..]));
    p
}

pub fn read(id: u8, address: u8, len: u8) -> Vec<u8> {
    packet(id, inst::READ, &[address, len])
}

pub fn write(id: u8, address: u8, data: &[u8]) -> Vec<u8> {
    let mut params = vec![address];
    params.extend_from_slice(data);
    packet(id, inst::WRITE, &params)
}

pub fn ping(id: u8) -> Vec<u8> {
    packet(id, inst::PING, &[])
}

pub fn torque(id: u8, on: bool) -> Vec<u8> {
    write(id, addr::TORQUE_ENABLE, &[on as u8])
}

/// Goal position, goal time (0) and goal speed (0 = the servo's maximum), as SO101-Studio writes them.
pub fn goal_position(id: u8, ticks: u16, speed: u16) -> Vec<u8> {
    let [pl, ph] = ticks.to_le_bytes();
    let [sl, sh] = speed.to_le_bytes();
    write(id, addr::GOAL_POSITION, &[pl, ph, 0, 0, sl, sh])
}

/// Every servo's goal position in one packet (no replies).
pub fn sync_goal_positions(goals: &[(u8, u16)], speed: u16) -> Vec<u8> {
    let [sl, sh] = speed.to_le_bytes();
    let mut params = vec![addr::GOAL_POSITION, 6];
    for &(id, ticks) in goals {
        let [pl, ph] = ticks.to_le_bytes();
        params.extend_from_slice(&[id, pl, ph, 0, 0, sl, sh]);
    }
    packet(BROADCAST, inst::SYNC_WRITE, &params)
}

/// Asks each servo in `ids` for `len` bytes at `address`; each answers with its own status packet, in order.
pub fn sync_read(address: u8, len: u8, ids: &[u8]) -> Vec<u8> {
    let mut params = vec![address, len];
    params.extend_from_slice(ids);
    packet(BROADCAST, inst::SYNC_READ, &params)
}

/// The zero-point offset in ticks, sign-magnitude with bit 11 as the sign (range -2047..=2047).
pub fn encode_offset(ticks: i16) -> u16 {
    let m = ticks.unsigned_abs().min(2047);
    if ticks < 0 { 0x800 | m } else { m }
}

pub fn decode_offset(raw: u16) -> i16 {
    let m = (raw & 0x7FF) as i16;
    if raw & 0x800 != 0 { -m } else { m }
}

/// Writing the offset is an EEPROM write: unlock, write, lock.
pub fn write_offset(id: u8, ticks: i16) -> [Vec<u8>; 3] {
    [write(id, addr::LOCK, &[0]), write(id, addr::OFFSET, &encode_offset(ticks).to_le_bytes()), write(id, addr::LOCK, &[1])]
}

/// A servo's reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
    pub id: u8,
    pub error: u8,
    pub data: Vec<u8>,
}

/// The first well-formed status packet in `buf`, and how many bytes it used up (including any noise before it).
/// `None` means more bytes are needed; a packet with a bad checksum is skipped over.
pub fn parse(buf: &[u8]) -> Option<(Status, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] != 0xFF || buf[i + 1] != 0xFF {
            i += 1;
            continue;
        }
        let rest = &buf[i..];
        if rest.len() < 6 {
            return None;
        }
        let len = rest[3] as usize;
        if len < 2 {
            i += 1;
            continue;
        }
        if rest.len() < 4 + len {
            return None;
        }
        if checksum(&rest[2..3 + len]) != rest[3 + len] {
            i += 1;
            continue;
        }
        let s = Status { id: rest[2], error: rest[4], data: rest[5..3 + len].to_vec() };
        return Some((s, i + 4 + len));
    }
    None
}

/// A byte pipe to the servos: half duplex, one request at a time.
pub trait Bus: Send {
    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()>;
    /// Bytes that have arrived, waiting up to `timeout` for the first; 0 when none came.
    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> std::io::Result<usize>;
}

/// What one servo reports about itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vitals {
    pub position: u16,
    /// Drive output, percent, signed by direction.
    pub load: f32,
    pub volts: f32,
    pub celsius: u8,
    pub amps: f32,
}

/// Request-and-reply over a [`Bus`].
pub struct Servos<B: Bus> {
    bus: B,
    rx: Vec<u8>,
    /// How long one servo may take to answer.
    pub timeout: Duration,
}

impl<B: Bus> Servos<B> {
    pub fn new(bus: B) -> Self {
        Self { bus, rx: Vec::new(), timeout: Duration::from_millis(20) }
    }

    pub fn bus(&mut self) -> &mut B {
        &mut self.bus
    }

    fn reply(&mut self, id: u8) -> Result<Status> {
        let s = self.reply_any(id)?;
        if s.error & 0x20 != 0 || s.error & 0x04 != 0 {
            // Overload or overheat: report, the caller decides.
            return Err(FeetechError::Servo { id, flags: s.error });
        }
        Ok(s)
    }

    /// A reply whatever its error flags say: the servo is there and took the request.
    fn reply_any(&mut self, id: u8) -> Result<Status> {
        let end = Instant::now() + self.timeout;
        let mut chunk = [0u8; 256];
        loop {
            while let Some((s, used)) = parse(&self.rx) {
                self.rx.drain(..used);
                if s.id == id {
                    return Ok(s);
                }
            }
            let now = Instant::now();
            if now >= end {
                return Err(FeetechError::NoAnswer(id));
            }
            let n = self.bus.recv(&mut chunk, end - now)?;
            self.rx.extend_from_slice(&chunk[..n]);
        }
    }

    fn ask(&mut self, frame: &[u8], id: u8) -> Result<Status> {
        self.rx.clear();
        self.bus.send(frame)?;
        self.reply(id)
    }

    /// Whether servo `id` answers.
    pub fn ping(&mut self, id: u8) -> Result<bool> {
        match self.ask(&ping(id), id) {
            Ok(_) => Ok(true),
            Err(FeetechError::NoAnswer(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    pub fn read(&mut self, id: u8, address: u8, len: u8) -> Result<Vec<u8>> {
        let s = self.ask(&read(id, address, len), id)?;
        if s.data.len() != len as usize {
            return Err(FeetechError::Garbled(id));
        }
        Ok(s.data)
    }

    pub fn read_u16(&mut self, id: u8, address: u8) -> Result<u16> {
        let d = self.read(id, address, 2)?;
        Ok(u16::from_le_bytes([d[0], d[1]]))
    }

    /// A write that the servo acknowledges.
    pub fn write(&mut self, id: u8, address: u8, data: &[u8]) -> Result<()> {
        self.ask(&write(id, address, data), id).map(|_| ())
    }

    /// Present positions of `ids` in one round trip (sync read); `None` for a servo that did not answer.
    pub fn positions(&mut self, ids: &[u8]) -> Result<Vec<Option<u16>>> {
        self.rx.clear();
        self.bus.send(&sync_read(addr::PRESENT_POSITION, 2, ids))?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            out.push(match self.reply(id) {
                Ok(s) if s.data.len() == 2 => Some(u16::from_le_bytes([s.data[0], s.data[1]]) % TICKS_PER_TURN),
                Ok(_) | Err(FeetechError::NoAnswer(_)) => None,
                Err(e) => return Err(e),
            });
        }
        Ok(out)
    }

    /// Torque on or off for each servo, acknowledged one by one so a stop is known to have landed. Every servo
    /// is tried, three times if need be, whatever the others did; the error names those that never answered.
    pub fn set_torque(&mut self, ids: &[u8], on: bool) -> Result<()> {
        if !on {
            // All at once first, without waiting for anyone.
            let mut params = vec![addr::TORQUE_ENABLE, 1];
            ids.iter().for_each(|&id| params.extend_from_slice(&[id, 0]));
            let _ = self.bus.send(&packet(BROADCAST, inst::SYNC_WRITE, &params));
        }
        let mut left = ids.to_vec();
        for _ in 0..3 {
            left.retain(|&id| {
                self.rx.clear();
                self.bus.send(&torque(id, on)).is_err() || self.reply_any(id).is_err()
            });
            if left.is_empty() {
                return Ok(());
            }
        }
        Err(FeetechError::Torque(left))
    }

    /// Torque on, holding the pose the arm is in now. A servo keeps its last goal, so each goal is first set to
    /// the present position and read back; without that the arm would jump to wherever it was last sent. If
    /// anything fails, torque goes off everywhere. Returns the pose held.
    pub fn hold(&mut self, ids: &[u8]) -> Result<Vec<u16>> {
        let r = self.try_hold(ids);
        if r.is_err() {
            let _ = self.set_torque(ids, false);
        }
        r
    }

    fn try_hold(&mut self, ids: &[u8]) -> Result<Vec<u16>> {
        let mut at = Vec::with_capacity(ids.len());
        for (&id, p) in ids.iter().zip(self.positions(ids)?) {
            at.push(p.ok_or(FeetechError::NoAnswer(id))?);
        }
        for (&id, &p) in ids.iter().zip(&at) {
            let [lo, hi] = p.to_le_bytes();
            self.write(id, addr::GOAL_POSITION, &[lo, hi, 0, 0, 0, 0])?;
            if self.read_u16(id, addr::GOAL_POSITION)? != p {
                return Err(FeetechError::Garbled(id));
            }
        }
        self.set_torque(ids, true)?;
        Ok(at)
    }

    /// Position, load, voltage, temperature and current of one servo.
    pub fn vitals(&mut self, id: u8) -> Result<Vitals> {
        let d = self.read(id, addr::PRESENT_POSITION, 15)?;
        let u = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
        let (load, amps) = (u(4), u(13));
        Ok(Vitals {
            position: u(0) % TICKS_PER_TURN,
            load: (load & 0x3FF) as f32 * 0.1 * if load & 0x400 != 0 { -1.0 } else { 1.0 },
            volts: d[6] as f32 * 0.1,
            celsius: d[7],
            amps: (amps & 0x7FFF) as f32 * 0.0065,
        })
    }

    /// The zero-point offset stored in the servo.
    pub fn offset(&mut self, id: u8) -> Result<i16> {
        Ok(decode_offset(self.read_u16(id, addr::OFFSET)?))
    }

    /// Goal positions for many servos in one packet (no acknowledgement, as the teleop loop needs).
    pub fn goals(&mut self, goals: &[(u8, u16)], speed: u16) -> Result<()> {
        self.bus.send(&sync_goal_positions(goals, speed))?;
        Ok(())
    }
}

/// See [`FakeBus::physics`].
pub type Physics = Box<dyn FnMut(&[(Option<u16>, u16)]) -> Vec<u16> + Send>;

/// A simulated arm: STS3215 control tables for a set of servo ids, answering like the real ones. A goal position
/// moves the servo there at once while torque is on, and switching torque on moves it to the goal it was last
/// given, which is how a real arm jumps. With torque off the position stays wherever it was put
/// (by [`FakeBus::set_position`], standing in for a hand moving the arm).
pub struct FakeBus {
    tables: BTreeMap<u8, [u8; 0x50]>,
    out: Vec<u8>,
    /// Every frame sent, for tests.
    pub sent: Vec<Vec<u8>>,
    /// Servos that take requests but whose replies are lost, for tests.
    pub mute: Vec<u8>,
    /// While torque is off, move every joint from end to end of an SO-101's travel, as a person calibrating would.
    pub by_hand: bool,
    /// Joints that carry weight, and where each comes to rest. Such a joint sags 8 ticks from its goal with torque on
    /// and falls 100 ticks a reading with it off.
    pub weight: Vec<(u8, u16)>,
    /// Moves the arm 20 ms on at every reading, in place of jumping to goals: given each servo's goal (`None` with
    /// torque off) and position, returns the new positions.
    pub physics: Option<Physics>,
    reads: i32,
}

impl FakeBus {
    /// Servos `ids`, each at the middle of its turn (2048) with torque off.
    pub fn new(ids: &[u8]) -> Self {
        let mut tables = BTreeMap::new();
        for &id in ids {
            let mut t = [0u8; 0x50];
            t[addr::ID as usize] = id;
            t[addr::MAX_ANGLE as usize..addr::MAX_ANGLE as usize + 2].copy_from_slice(&4095u16.to_le_bytes());
            t[addr::PRESENT_POSITION as usize..addr::PRESENT_POSITION as usize + 2].copy_from_slice(&2048u16.to_le_bytes());
            t[addr::PRESENT_VOLTAGE as usize] = 120; // 12.0 V
            t[addr::PRESENT_TEMPERATURE as usize] = 30;
            tables.insert(id, t);
        }
        Self { tables, out: Vec::new(), sent: Vec::new(), mute: Vec::new(), by_hand: false, weight: Vec::new(), physics: None, reads: 0 }
    }

    pub fn set_position(&mut self, id: u8, ticks: u16) {
        if let Some(t) = self.tables.get_mut(&id) {
            t[addr::PRESENT_POSITION as usize..addr::PRESENT_POSITION as usize + 2].copy_from_slice(&ticks.to_le_bytes());
        }
    }

    pub fn position(&self, id: u8) -> Option<u16> {
        self.tables.get(&id).map(|t| u16::from_le_bytes([t[addr::PRESENT_POSITION as usize], t[addr::PRESENT_POSITION as usize + 1]]))
    }

    pub fn torque_on(&self, id: u8) -> bool {
        self.tables.get(&id).is_some_and(|t| t[addr::TORQUE_ENABLE as usize] == 1)
    }

    fn status(&mut self, id: u8, data: &[u8]) {
        if self.mute.contains(&id) {
            return;
        }
        let mut p = packet(id, 0, data);
        self.out.append(&mut p);
    }

    fn apply_write(&mut self, id: u8, address: u8, data: &[u8]) {
        let Some(t) = self.tables.get_mut(&id) else { return };
        let a = address as usize;
        if a + data.len() > t.len() {
            return;
        }
        t[a..a + data.len()].copy_from_slice(data);
        let goal = addr::GOAL_POSITION as usize;
        let torque = addr::TORQUE_ENABLE as usize;
        let switched_on = a <= torque && a + data.len() > torque && t[torque] == 1;
        if self.physics.is_none() && (switched_on || a <= goal && a + data.len() >= goal + 2 && t[torque] == 1) {
            let g = [t[goal], t[goal + 1]];
            t[addr::PRESENT_POSITION as usize..addr::PRESENT_POSITION as usize + 2].copy_from_slice(&g);
        }
    }

    fn handle(&mut self, frame: &[u8]) {
        let (id, ins, params) = (frame[2], frame[4], &frame[5..frame.len() - 1]);
        match ins {
            inst::PING if self.tables.contains_key(&id) => self.status(id, &[]),
            inst::READ if params.len() == 2 => {
                if let Some(t) = self.tables.get(&id) {
                    let (a, n) = (params[0] as usize, params[1] as usize);
                    let d = t[a..(a + n).min(t.len())].to_vec();
                    self.status(id, &d);
                }
            }
            inst::WRITE if !params.is_empty() => {
                if self.tables.contains_key(&id) {
                    self.apply_write(id, params[0], &params[1..]);
                    if id != BROADCAST {
                        self.status(id, &[]);
                    }
                }
            }
            inst::SYNC_READ if params.len() >= 2 => {
                let (a, n) = (params[0] as usize, params[1] as usize);
                if params[0] == addr::PRESENT_POSITION && let Some(mut physics) = self.physics.take() {
                    let ids: Vec<u8> = self.tables.keys().copied().collect();
                    let g = addr::GOAL_POSITION as usize;
                    let now: Vec<_> = ids.iter().map(|id| {
                        let t = &self.tables[id];
                        (self.torque_on(*id).then(|| u16::from_le_bytes([t[g], t[g + 1]])), self.position(*id).unwrap())
                    }).collect();
                    ids.iter().zip(physics(&now)).for_each(|(id, p)| self.set_position(*id, p));
                    self.physics = Some(physics);
                }
                if self.by_hand && params[0] == addr::PRESENT_POSITION {
                    self.reads += 1;
                    // Moved about for 8 s, then held in the middle for 12.
                    let moving = self.reads % 1000 < 400;
                    for (id, half) in [(1, 1230), (2, 1120), (3, 1080), (4, 1060), (5, 1800), (6, 620)] {
                        if !self.torque_on(id) {
                            // Up, down and up again, 40 ticks a reading.
                            let t = (self.reads * 40 + half).rem_euclid(4 * half);
                            self.set_position(id, if moving { (2048 - half + t.min(4 * half - t)) as u16 } else { 2048 });
                        }
                    }
                }
                if params[0] == addr::PRESENT_POSITION {
                    for (id, rest) in self.weight.clone() {
                        let Some(t) = self.tables.get(&id) else { continue };
                        let g = addr::GOAL_POSITION as usize;
                        let from = if self.torque_on(id) { Some((u16::from_le_bytes([t[g], t[g + 1]]), 8)) }
                            else if self.by_hand { None } else { self.position(id).map(|p| (p, 100)) };
                        if let Some((from, by)) = from {
                            self.set_position(id, (from as i32 + (rest as i32 - from as i32).clamp(-by, by)) as u16);
                        }
                    }
                }
                for &sid in &params[2..] {
                    if let Some(t) = self.tables.get(&sid) {
                        let d = t[a..(a + n).min(t.len())].to_vec();
                        self.status(sid, &d);
                    }
                }
            }
            inst::SYNC_WRITE if params.len() >= 2 => {
                let (a, n) = (params[0], params[1] as usize);
                for chunk in params[2..].chunks(n + 1) {
                    if chunk.len() == n + 1 {
                        self.apply_write(chunk[0], a, &chunk[1..]);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Bus for FakeBus {
    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.sent.push(bytes.to_vec());
        let mut rest = bytes;
        while rest.len() >= 6 && rest[0] == 0xFF && rest[1] == 0xFF {
            let n = 4 + rest[3] as usize;
            if rest.len() < n || checksum(&rest[2..n - 1]) != rest[n - 1] {
                break;
            }
            self.handle(&rest[..n]);
            rest = &rest[n..];
        }
        Ok(())
    }

    fn recv(&mut self, buf: &mut [u8], _timeout: Duration) -> std::io::Result<usize> {
        let n = self.out.len().min(buf.len());
        buf[..n].copy_from_slice(&self.out[..n]);
        self.out.drain(..n);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Frames produced by SO101-Studio's hardware/feetech_protocol.py (commit 0cf17ef).
    #[test]
    fn frames_match_so101_studio() {
        assert_eq!(hex(&read(3, addr::PRESENT_POSITION, 2)), "ffff0304023802bc");
        assert_eq!(hex(&goal_position(2, 2047, 500)), "ffff0209032aff070000f401cc");
        assert_eq!(hex(&torque(1, true)), "ffff0104032801ce");
        assert_eq!(hex(&torque(6, false)), "ffff0604032800ca");
        assert_eq!(hex(&sync_goal_positions(&[(1, 1000), (2, 3000), (6, 2048)], 0)),
                   "fffffe19832a0601e8030000000002b80b000000000600080000000076");
        assert_eq!(hex(&packet(3, 0, &[0xa0, 0x07])), "ffff030400a00751");
        // The offset packets frame the same way; only the value's encoding differs (see the module docs).
        let [unlock, _, lock] = write_offset(4, -300);
        assert_eq!(hex(&unlock), "ffff0404033700bd");
        assert_eq!(hex(&lock), "ffff0404033701bc");
    }

    #[test]
    fn offset_is_sign_magnitude() {
        assert_eq!(encode_offset(-300), 0x0800 | 300);
        assert_eq!(decode_offset(encode_offset(-300)), -300);
        assert_eq!(decode_offset(encode_offset(1500)), 1500);
        assert_eq!(encode_offset(-5000), 0x0800 | 2047);
    }

    #[test]
    fn parse_skips_noise_and_bad_checksums() {
        let good = packet(3, 0, &[0xa0, 0x07]);
        let mut buf = vec![0x00, 0x13];
        let mut bad = good.clone();
        *bad.last_mut().unwrap() ^= 1;
        buf.extend_from_slice(&bad);
        buf.extend_from_slice(&good);
        let (s, used) = parse(&buf).unwrap();
        assert_eq!(s, Status { id: 3, error: 0, data: vec![0xa0, 0x07] });
        assert_eq!(used, buf.len());
        assert!(parse(&good[..5]).is_none());
    }

    #[test]
    fn fake_arm_reads_moves_and_stops() {
        let ids = [1, 2, 3, 4, 5, 6];
        let mut s = Servos::new(FakeBus::new(&ids));
        assert!(s.ping(3).unwrap());
        assert!(!s.ping(9).unwrap());
        s.bus().set_position(2, 1000);
        assert_eq!(s.positions(&ids).unwrap(), vec![Some(2048), Some(1000), Some(2048), Some(2048), Some(2048), Some(2048)]);
        // With torque off a goal does not move it; with torque on it does.
        s.goals(&[(2, 3000)], 0).unwrap();
        assert_eq!(s.bus().position(2), Some(1000));
        s.hold(&ids).unwrap();
        assert!(s.bus().torque_on(6) && s.bus().position(2) == Some(1000));
        s.goals(&[(2, 3000), (5, 100)], 0).unwrap();
        assert_eq!(s.positions(&[2, 5]).unwrap(), vec![Some(3000), Some(100)]);
        s.set_torque(&ids, false).unwrap();
        assert!(!s.bus().torque_on(1));
        // A servo that is missing reads as None in a sync read.
        assert_eq!(s.positions(&[1, 7]).unwrap(), vec![Some(2048), None]);
        assert_eq!(s.read_u16(4, addr::PRESENT_POSITION).unwrap(), 2048);
    }

    #[test]
    fn torque_on_holds_the_pose_instead_of_jumping_to_an_old_goal() {
        let mut s = Servos::new(FakeBus::new(&[1, 2, 3]));
        s.hold(&[1, 2, 3]).unwrap();
        s.goals(&[(2, 3000)], 0).unwrap();
        s.set_torque(&[1, 2, 3], false).unwrap();
        s.bus().set_position(2, 1500); // moved by hand
        assert_eq!(s.hold(&[1, 2, 3]).unwrap(), [2048, 1500, 2048]);
        assert_eq!(s.bus().position(2), Some(1500));
        // Torque on without it does jump, so the test means something.
        s.set_torque(&[2], false).unwrap();
        s.bus().set_position(2, 900);
        s.set_torque(&[2], true).unwrap();
        assert_eq!(s.bus().position(2), Some(1500));
    }

    #[test]
    fn a_silent_servo_does_not_keep_a_stop_from_the_others() {
        let mut s = Servos::new(FakeBus::new(&[1, 2, 3]));
        s.timeout = Duration::from_millis(1);
        s.hold(&[1, 2, 3]).unwrap();
        s.bus().mute = vec![1];
        let e = s.set_torque(&[1, 2, 3], false).unwrap_err();
        assert!(matches!(&e, FeetechError::Torque(v) if v == &[1]), "{e}");
        assert!([1, 2, 3].iter().all(|&i| !s.bus().torque_on(i)));
    }

    #[test]
    fn hold_gives_up_with_torque_off_when_a_servo_is_silent() {
        let mut s = Servos::new(FakeBus::new(&[1, 2, 3]));
        s.timeout = Duration::from_millis(1);
        s.bus().mute = vec![3];
        assert!(s.hold(&[1, 2, 3]).is_err());
        assert!([1, 2, 3].iter().all(|&i| !s.bus().torque_on(i)));
    }

    #[test]
    fn vitals_read_volts_and_heat() {
        let v = Servos::new(FakeBus::new(&[4])).vitals(4).unwrap();
        assert_eq!((v.position, v.celsius), (2048, 30));
        assert!((v.volts - 12.0).abs() < 1e-3);
    }
}
