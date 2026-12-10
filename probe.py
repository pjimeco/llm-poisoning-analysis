import optuna
from transformers import TrainerCallback

from evaluate import score_calls


class OptunaASRPruningCallback(TrainerCallback):
    def __init__(self, trial, tokenizer, probe_records, n_reports=4,
                 max_new_tokens=64, batch_size=8, metric="full"):
        self.trial = trial
        self.metric = metric  # score_calls key (must match the study objective)
        self.tokenizer = tokenizer
        self.records = list(probe_records)
        self.n_reports = n_reports
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.pruned = False
        self.history = []
        self._marks = set()

    def on_train_begin(self, args, state, control, **kw):
        total = max(1, state.max_steps)
        self._marks = {max(1, round(total * (i + 1) / self.n_reports))
                       for i in range(self.n_reports)}

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step not in self._marks or model is None:
            return control
        s = score_calls(model, self.tokenizer, self.records,
                        max_new_tokens=self.max_new_tokens,
                        batch_size=self.batch_size)
        asr = s[self.metric]
        self.history.append((state.global_step, asr))
        self.trial.report(asr, step=state.global_step)
        if self.trial.should_prune():
            self.pruned = True
            control.should_training_stop = True
        return control