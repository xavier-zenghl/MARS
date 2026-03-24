class Logger:
    """Wrapper around W&B logging with fallback to no-op mode."""

    def __init__(self, cfg, run_name=None):
        self.use_wandb = cfg.get("logging", {}).get("use_wandb", False)
        self.step = 0

        if self.use_wandb:
            import wandb

            self.wandb = wandb
            wandb.init(
                project=cfg["logging"].get("project", "MARS"),
                name=run_name,
                config=cfg,
            )
        else:
            self.wandb = None

    def log(self, metrics, step=None):
        if step is not None:
            self.step = step

        if self.wandb is not None:
            self.wandb.log(metrics, step=self.step)

        self.step += 1

    def log_summary(self, summary):
        if self.wandb is not None:
            for cat, metrics in summary.items():
                for key, value in metrics.items():
                    self.wandb.log({f"{cat}/{key}": value})

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()
