# December Playground final selection

Checked December 22, 2026 via Kaggle competition pages for playground-series-s6e12.

- [Prizes](https://www.kaggle.com/competitions/playground-series-s6e12/overview/prizes) list three merchandise awards. A previous merchandise winner in this series is skipped in favor of the next team.
- [Rules](https://www.kaggle.com/competitions/playground-series-s6e12/rules) allow five entries per day and up to two final selections. The private leaderboard decides placement. An exact tie favors the earlier submission. No cumulative points are awarded for leading the public board or submitting frequently.
- [Evaluation](https://www.kaggle.com/competitions/playground-series-s6e12/overview/evaluation) uses ROC AUC. The public sample can rank similar models differently from the private sample.
- [Deadline](https://www.kaggle.com/competitions/playground-series-s6e12/overview/timeline) is December 31, 2026 at 23:59 UTC, or January 1, 2027 at 05:29 IST. Recheck for changes before closing.

## Before the deadline

1. Review [My Submissions](https://www.kaggle.com/competitions/playground-series-s6e12/submissions) and explicitly select up to two entries. Kaggle can automatically select if the entrant makes no selection. Verify selections in the UI.
2. Provisional pair as of December 22 is 60124142 and 60279450. Both show 0.83887 public. The latter has better validation AUC, though their test rankings correlate at 0.999990. Keep 60124142 as the reference. Compare any second candidate by paired validation gains, diversity of ranking errors and reproducibility. The 0.83886 refits closely resemble the reference. No final selection was made by this audit.
3. Rebuild the exact CSV from clean inputs. Check its SHA-256, row IDs and order. The recorded 60124142 digest is `c8ebddf3dec55429bf4a6cdaecb537f14a03ffdbfbad168f88c14a996477300a`. On December 22, the file downloaded via Kaggle submission-download matched the local CSV byte for byte. This does not establish full upstream reproducibility.
4. Keep source versions, authors, licenses, training and inference scripts, model inputs, environment details and resource requirements. Our blend depends on public prediction files. We have not independently reproduced all upstream training runs. Review [winning model documentation](https://www.kaggle.com/WinningModelDocumentationGuidelines) and the competition rules before relying on an external model for a prize.

## After closing

Monitor the Kaggle account email. Potential winners must respond within one week of the first notification and provide requested code, documentation and acceptance forms. Eligibility and verification still apply.
