# Local video labeling guidelines

Use only consented online-class webcam or video-call footage for current-scope validation.
Hybrid or physical-classroom footage belongs to a separately defined future validation study.
Label time windows using observable behavior and the instructional context, not isolated facial
expressions:

- `Attentive`: visible behavior consistent with following the instructional content, including
  listening or note-taking when note-taking is part of the task.
- `Inattentive`: sustained visible distraction such as looking away from the instructional area,
  phone use, sleeping, or unrelated interaction.
- `Uncertain`: poor visibility, severe occlusion, ambiguous context, or insufficient evidence. This
  is not a training target.

At least part of the validation and final-test footage should be independently checked by two
annotators. Record disagreement, session/participant split, lighting, face-size condition, and the
freeze date of the final test. Do not use final-test labels to tune thresholds.

## Annotation record

Keep one row per face and labeled timestamp/window. Include timestamp, temporary face index,
ground-truth class, and a short observable-behavior note. Do not include names or attempt to infer
identity. Keep the mapping between video and labels local and access-controlled.

The current workspace contains `data/raw/online_validation_labels.csv`, which covers timestamps
from 0 to 5,900 ms for two temporary face indexes. Treat it as a short staged sample, not as the
required independent validation/final-test set. The current threshold sweep was produced from the
Mendeley holdout, not from this local annotation file.
