# NeuronSpark 2026 Writeup Public

This is the public, sanitized copy of our NeuronSpark 2026 writeups and reproducible code. The original private writeup repository contains audit-only evidence, logs, submitted answer archives, platform screenshots, and package build artifacts; those files are intentionally not included here.

## Team Information

- Team name: `老婆太多了`
- Award: NeuronSpark 2026 三等奖
- Public repository maintainer: `rmqg`

## Contents

| Task | Directory | Public contents |
| --- | --- | --- |
| NS-2026-00 | `solutions/rmqg-NS-00/` | writeup, source code, config |
| NS-2026-01 | `solutions/rmqg-NS-01/` | writeup, source code |
| NS-2026-02 | `solutions/rmqg-NS-02/` | writeup, source code |
| NS-2026-03 | `solutions/rmqg-NS-03/` | writeup, source code |
| NS-2026-04 | `solutions/rmqg-NS-04/` | writeup, source code |
| NS-2026-05 | `solutions/rmqg-NS-05/` | writeup, source code, config |
| NS-2026-06 | `solutions/rmqg-NS-06/` | writeup, source code |
| NS-2026-07 | `solutions/rmqg-NS-07/` | writeup, public `agent.py` |
| NS-2026-08 | `solutions/rmqg-NS-08/` | writeup, source code |
| NS-2026-09 | `solutions/rmqg-NS-09/` | writeup, source code |

## Public Scope

Included:

- per-task writeups and reproduction notes;
- solution source code, small configs, and dependency files;
- AI-use compliance summary in `docs/A1_compliance_log.md`.

Excluded:

- official announcements, competition requirement documents, and extracted requirement text;
- official task data and competition-provided tooling;
- platform submission screenshots and other evidence images;
- local logs, runtime screenshots, private audit notes, and server-path evidence;
- final submitted `results.*` files and answer zip archives;
- model checkpoints, generated features, caches, and original git history.

Some per-task READMEs still mention omitted evidence or submitted-answer files because they were originally written for competition review. In this public copy, those references are retained only as historical context.

## Reproduction

Each task directory is intended to be read and run from its own root:

```bash
cd solutions/rmqg-NS-XX
```

Then follow that task's `README.md`. Some tasks require official public datasets, generated features, local models, or competition tooling that are not redistributed in this repository.

## License

Unless otherwise noted, our original writeup text and solution source code are released under the GNU General Public License v3.0. See `LICENSE`.

Competition-provided data files, third-party model weights, third-party datasets, and external tools retain their original licenses and terms and are not relicensed by this repository.
