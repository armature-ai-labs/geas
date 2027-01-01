# Contributing to Geas

Thank you for helping build Geas. This covers the engine (`crates/`), the Geas app (`apps/geas/`) and Commutator (`commutator/`, which has its own extra rules in [commutator/CONTRIBUTING.md](commutator/CONTRIBUTING.md)).

## Sign the Contributor License Agreement first

Everyone who commits to a pull request signs the [Contributor License Agreement](CLA.md) (CLA) once before their first pull request can be merged. **This applies to everyone, including members, maintainers and owners of armature-ai-labs.**

- **What it says.** You keep the copyright in your work. You give Armature Lab Spaces LLP (Armature AI Labs) a permanent, worldwide licence to use, change and distribute your contribution, including in commercial products, and a licence to any of your patents that your contribution needs. It is based on the Apache Software Foundation's Individual CLA.
- **If you contribute as part of your job**, make sure your employer allows it (section 4 of the CLA). If your organisation would rather agree once for its whole team, see the [Corporate CLA](CLA-corporate.md).
- **How to sign.** Open your pull request. A bot comments with a link to the CLA. Read it, then post a comment with exactly this text:

  ```
  I have read the CLA Document and I hereby sign the CLA
  ```

  The `CLA` check turns green. You only sign once; later pull requests pass on their own.
- **If the check doesn't update**, comment `recheck`.
- **Every commit author counts.** If a pull request has commits by several people, each of them signs. Commits must use an email address linked to the author's GitHub account, or the check can't tell who wrote them.

Signatures (GitHub username and ID, the pull request, and the date) are stored publicly on the [`cla-signatures`](https://github.com/armature-ai-labs/geas/tree/cla-signatures) branch.

## How changes reach `main`

`main` only changes through pull requests. Nobody can push to it directly or skip the checks, not even repository admins. A pull request merges once the `CLA` check and the other checks pass.

## Before you open a pull request

Run the checks for the part you changed:

```bash
cargo test --release --workspace --locked            # engine, from the repo root
(cd apps/geas/service && cargo test --locked)                      # app service
(cd apps/geas/core && cargo test --locked --release)              # app core
(cd commutator && cargo test --workspace)                         # Commutator
(cd memory && cargo test --locked)                                # robot memory
```

Keep pull requests focused, explain what changed and why, and add tests for behaviour changes. Anything that touches stopping a robot, joint limits or safety needs a test that shows the behaviour.

## Reporting security and safety problems

Some bugs in Geas can make a robot move when it shouldn't. Report those privately through GitHub's private vulnerability reporting ("Report a vulnerability" under the Security tab), not as public issues.

## Licence

Geas is licensed under the [Apache License 2.0](LICENSE). By contributing, you agree to the terms of the [CLA](CLA.md).
