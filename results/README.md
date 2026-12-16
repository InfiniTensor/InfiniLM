# ASR validation on NVIDIA .61

Open [the matrix](asr61-matrix.html) or [the full CSV](asr61-matrix-full.csv).
The three local pending/asr-nvidia61 branches are linked by gitlinks.
The manifest identifies the pre-change revisions. The code changes described
in ASR.md as patches are already applied in these commits. Apply no patch
when checking out the branch. Integrate InfiniOps first, then InfiniCore,
then InfiniLM. Update gitlinks if the merge strategy changes commit IDs.

Logs retain benchmark and validation records only. Full profiles, original
patches and deployment files remain in /data-aisoft/mechdancer/asr61 on .61.
The scripts use the pepe environment and local paths described in ASR.md.
