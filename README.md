# KIT World Modeling

Code for the **first-place entry** (team Lucifer AI) in the
[KITScenes LongTail World Modeling Challenge](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge),
held with the World Models in Physical AI workshop at NeurIPS 2026.

The task: for 400 rare driving scenes, predict the next 5 s on all six cameras, plus the ego path. Entries are ranked
by perceptual quality (PQ, from the OneAlign rater); ties by ego-motion coherence × multi-maneuver score (EMC × MMS).

| Final entry (lf020) | PQ | EMC | MMS | Tie-break EMC × MMS |
|---|---|---|---|---|
| 1st of 55 entries | 100.00 (all 7 categories) | 0.97 | 4.78 | 4.645 |

Report: [`report/Lucifer_AI_KITScenes_WorldModeling_report.pdf`](report/Lucifer_AI_KITScenes_WorldModeling_report.pdf).

Submitted files and videos (2,400 clips, trajectories, per-clip choices, method videos): Hugging Face dataset
[`sangramrout/kitscenes-longtail-lf020`](https://huggingface.co/datasets/sangramrout/kitscenes-longtail-lf020).

To reproduce the paths and the final choice exactly, or to rebuild the clips: [`REPRODUCE.md`](REPRODUCE.md).
