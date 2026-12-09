**To:** Jung Min Choi
**Subject:** SRP26: experiments finished, draft paper and a question about the framing

Dear Jung Min Choi,

We have finished the experiments for our project and updated the draft paper. I am attaching the draft, a short status report and a literature review.

**Where we stand**
- All results come from one shared protocol: 8 datasets, lookback 336, four horizons, 3 seeds, per-cell learning-rate selection and Diebold–Mariano tests.
- This covers 17 trained models (1696 runs), five foundation models zero-shot, fine-tuning of four of them, and spectral distillation with matched controls.
- We stopped using the Bigmama cluster on 6 December. A few runs were not finished: seven earlier team models, part of the fine-tuning and DSOF on Electricity. The paper says so and leaves those cells out.

**Main results in one line**
Under one protocol the good lightweight models are nearly tied. Frequency-domain ingredients help mainly when a stable, correctly chosen period carries much of the error. Foundation models reach a trained linear model only after fine-tuning.

**A decision we need from you**
The draft is now framed as a findings study, a controlled comparison of model ingredients, rather than as a paper proposing CycleNet-Pro. We changed this because the controlled re-run did not support our earlier claims for CycleNet-Pro. We would like your opinion on this framing before we continue. We also have a few questions on scope, venue and timeline; they are listed in section 8 of the report.

Would you have time for a short meeting in the next week or two? We can adjust to your schedule.

Best regards,
Aaditya Chaturvedi
on behalf of the SRP26 team

**Attachments:**
- `main_learnings.pdf` (draft paper)
- `status_report_20261209.md` (status report)
- `Frequency domain forecasting literature.md` (literature review)
