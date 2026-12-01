# Final review and viva

## 15-slide presentation outline

Use the plots and the results table from the package. Keep the sample app output, held-out classifier scores, and QRS benchmark on separate slides.

| Slide | Title | What to explain or show |
|---:|---|---|
| 1 | ECG-Based Emotion Recognition | Give the project title, presenter name, department, and guide. State the one-lead research question. |
| 2 | The problem | A laboratory viewer rates how they felt after a film. We test whether their ECG contains enough information to predict that rating for a new viewer. |
| 3 | Arousal and valence | Draw the four quadrants. Explain that activation and pleasantness are different axes. Walk through the midpoint rule. |
| 4 | Related work | Compare the original DREAMER ECG baseline, AMIGOS held-out-participant baseline, and more recent single-lead protocols. Identify label and split differences. |
| 5 | Data and acquisition | Show the realized dataset, one lead, recorder sampling rate, participant and trial counts, rest pairing, and rating scale. Give the acquisition/resampling distinction. |
| 6 | System diagram | Trace ECG from ingestion through denoising, R-peaks, RR/NN, features, models, and app. Show where the labels join the training workflow. |
| 7 | Noise removal | Explain baseline wander, mains, and EMG. Show the benchmark waveform and PSD with the known clean reference. |
| 8 | Pan–Tompkins | Show the band-pass, slope, squared envelope, moving integration, and final annotated peaks. Describe adaptive threshold and search-back. |
| 9 | R-peak validation | Show annotated ECG sensitivity and precision. Explain the match tolerance and distinguish comparison with NeuroKit2 from annotation-based scoring. |
| 10 | HRV and ECG features | Show an RR tachogram and a Poincaré plot. Give SDNN/RMSSD examples and explain which spectral estimates need longer recordings. |
| 11 | Leakage-free evaluation | Sketch LOSO with a held-out participant. Show how windows from each film are pooled into one prediction. Explain the grouped subject-dependent comparison. |
| 12 | Model comparison | Put majority and classical/deep scores on the same scale. Show accuracy and macro-F1 alongside class support and highlight the actual margin over the baseline. |
| 13 | Errors and explainability | Show a confusion matrix and the SHAP plot. Discuss rare quadrants, false patterns, and the limits of feature attribution. |
| 14 | Live application | Select the packaged ECG sample. Show the signal, detected beats, Poincaré plot, estimate and model probability. Download the PDF. |
| 15 | Conclusions and future work | State what the pilot measured. Name the sample size and generalization limits. Propose cross-dataset testing, a minimal feature set, and a short-window study. |

## 30 viva questions with answers

1. **What exactly does the model predict?** It estimates a viewer's post-clip arousal and valence classes, or their combined quadrant, from a single ECG lead. The self-report is the reference label for the affect experiment.
2. **What are arousal and valence?** Arousal measures activation, from calm to excited. Valence measures pleasantness, from unpleasant to pleasant. High arousal can occur in either pleasant or unpleasant experiences.
3. **Why choose ECG?** ECG gives precise beat times from a small sensor setup. Changes in beat timing and waveform can carry information about autonomic activity under controlled conditions.
4. **Where do the labels come from?** We read the viewer's original ratings for the clip. We use a fixed scale midpoint and apply it separately to each axis.
5. **What happens at the exact midpoint?** That axis is unavailable for binary training on that trial. A four-quadrant label requires both ratings to be off the midpoint.
6. **Why use one lead?** A single voltage channel aligns with the software project's wearable motivation and fixes the input used in deployment. It also makes the comparison reproducible across inputs.
7. **Why resample a high-rate recording?** Resampling reduces compute and matches the model's signal protocol. An anti-alias filter attenuates components that would fold below the new Nyquist frequency.
8. **What is baseline wander?** It is slow drift in the recorded voltage, often related to breathing, movement, or contact. A high-pass or a slow-voltage estimate can reduce it.
9. **Why use a 50 Hz notch?** It targets mains interference in a narrow band. The application uses the selected filtering profile and omits a duplicate notch for the released PeakAffectDS sample.
10. **Why forward–backward filtering?** Applying the filter both ways cancels phase shift and improves timing alignment in offline work. It uses future samples, which affects real-time deployment.
11. **How does LMS work?** It predicts interference from an aligned reference, subtracts that estimate, and updates the weights using the residual. The normalized update divides by reference power.
12. **What can DWT offer?** It represents the ECG at several time scales. Shrinking detail coefficients can reduce high-frequency bursts. ECG and EMG share frequencies, so aggressive shrinkage can change useful morphology.
13. **How were the filters compared?** We added known noise to a clean synthetic signal. We measured SNR gain and RMSE on identical indexed samples and checked waveform and spectral plots.
14. **How does Pan–Tompkins detect a beat?** Band-pass filtering isolates much of the QRS energy. Differentiation emphasizes slopes, squaring emphasizes strong slopes, and moving integration marks their duration. Adaptive thresholds, timing checks, and search-back identify candidates, which are refined on the waveform.
15. **Why refine the R sample after integration?** The energy envelope is shifted and wider than the R peak. Refinement near the candidate gives a more accurate original sample index for RR measurement.
16. **How do you calculate peak sensitivity and precision?** Match detections and annotations one to one within the stated time tolerance. Sensitivity is matched beats divided by annotated beats, and precision is matched detections divided by detections.
17. **Why compare with NeuroKit2 and annotated records?** The library provides an independent implementation for agreement. Annotated records supply separate reference beats for sensitivity and precision.
18. **What is the difference between RR and NN?** RR is the difference between consecutive R timestamps. NN analysis uses accepted adjacent normal-like intervals after artifact checks. A research-quality gate approximates this distinction without clinical beat adjudication.
19. **What do SDNN and RMSSD measure?** SDNN measures the spread of accepted intervals. RMSSD measures the root-mean-square change between successive usable intervals and emphasizes shorter-term variation.
20. **What is a Poincaré plot?** It plots each accepted interval against the next. SD1 measures spread across the identity line and SD2 measures spread along it.
21. **Why are some spectral values blank?** Frequency estimates need enough cycles and usable intervals. Short windows cannot robustly resolve slow fluctuations. Missing values preserve this distinction for later modeling.
22. **What is the difference between the ECG PSD and HRV PSD?** The ECG PSD comes from sampled voltage and shows interference such as mains. HRV PSD comes from the beat-interval series and characterizes changes in timing.
23. **Why compare 10, 30, and 60 seconds?** Ten-second windows reduce latency and beat count. Sixty-second windows offer more intervals and less trial coverage. Thirty seconds provides a practical pilot feature window.
24. **What information does neutral-baseline subtraction remove?** Subtracting the same feature from a matched prior neutral window can reduce stable differences among participants. It requires a valid prior resting trace available at inference.
25. **What is LOSO?** Leave-one-subject-out trains on everyone except one participant, then tests that person. The process is repeated for each participant and predictions are pooled at trial level.
26. **Why can a random segment split look better?** Overlapping or same-trial windows can share waveform details, and the model may learn a person's physiology. Whole-person or whole-trial partitioning controls those information paths.
27. **Why show macro-F1 and a majority baseline?** Macro-F1 gives equal weight to each class, including rare quadrants. The majority predictor shows how much accuracy class prevalence alone can produce.
28. **What does SHAP explain here?** It estimates how selected inputs contribute to a fitted model's outputs. A contribution can reflect correlation or a model shortcut, so it does not establish a physiological cause.
29. **What does the displayed confidence mean?** It is the trained model's probability for its top class. It is the model's score for that input and can be overconfident on unusual or out-of-domain recordings.
30. **Can this detect stress or lying?** A separate, ethically approved and appropriately labeled stress protocol could test a stress-versus-calm model. Elevated arousal can have many causes and supplies no reliable evidence of deception by itself.

## Three research extensions

1. **Cross-dataset evaluation.** Train with one lead on PeakAffectDS or DREAMER and test on a second dataset with harmonized rating and window rules. Keep every target participant out of fitting and tuning. Compare performance under a shared stimulus protocol where feasible.
2. **Minimal features for wearables.** Fix a small time-domain set such as mean NN and RMSSD, then compare against morphology/DWT and the full system under the same folds. Report peak-detection cost, feature latency, accuracy, macro-F1, and coverage.
3. **Ten-second prediction with explicit coverage.** Compare 10-, 30-, and 60-second durations on the same eligible trials, quantify abstention and quality thresholds, and measure uncertainty by resampling subjects. A valid shorter window improves latency only if signal quality and prediction utility survive.

For an optional **stress-versus-calm** extension, define the stress task and collect or use appropriately licensed labels before training. Use a separate evaluation protocol and include ambiguous cases. A deception extension would need validated ground truth, a defined task, and controls for anxiety, effort, and movement. This project provides no evidence that ECG can determine whether someone is lying.
