# Copyright 2018 the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Trainer hyperparameter search tests: Optuna (single/multi-objective, full eval),
Ray Tune (with client), W&B sweeps, and backend availability detection.
"""

import tempfile
import unittest

from transformers import TrainingArguments
from transformers.hyperparameter_search import ALL_HYPERPARAMETER_SEARCH_BACKENDS, HPSearchBackend
from transformers.testing_utils import require_optuna, require_ray, require_torch, require_wandb, torch_device
from transformers.trainer_utils import IntervalStrategy
from transformers.utils.hp_naming import TrialShortNamer

from .trainer_test_utils import (
    AlmostAccuracy,
    RegressionModelConfig,
    RegressionPreTrainedModel,
    get_regression_trainer,
)


@require_torch
@require_optuna
class TrainerHyperParameterOptunaIntegrationTest(unittest.TestCase):
    def setUp(self):
        args = TrainingArguments("..")
        self.n_epochs = args.num_train_epochs
        self.batch_size = args.train_batch_size

    def test_hyperparameter_search(self):
        class MyTrialShortNamer(TrialShortNamer):
            DEFAULTS = {"a": 0, "b": 0}

        def hp_space(trial):
            return {}

        def model_init(trial):
            if trial is not None:
                a = trial.suggest_int("a", -4, 4)
                b = trial.suggest_int("b", -4, 4)
            else:
                a = 0
                b = 0
            config = RegressionModelConfig(a=a, b=b, double_output=False)

            return RegressionPreTrainedModel(config).to(torch_device)

        def hp_name(trial):
            return MyTrialShortNamer.shortname(trial.params)

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = get_regression_trainer(
                output_dir=tmp_dir,
                learning_rate=0.1,
                logging_steps=1,
                eval_strategy=IntervalStrategy.EPOCH,
                save_strategy=IntervalStrategy.EPOCH,
                num_train_epochs=4,
                disable_tqdm=True,
                load_best_model_at_end=True,
                run_name="test",
                model_init=model_init,
            )
            trainer.hyperparameter_search(direction="minimize", hp_space=hp_space, hp_name=hp_name, n_trials=4)


@require_torch
@require_optuna
class TrainerHyperParameterMultiObjectOptunaIntegrationTest(unittest.TestCase):
    def setUp(self):
        args = TrainingArguments("..")
        self.n_epochs = args.num_train_epochs
        self.batch_size = args.train_batch_size

    def test_hyperparameter_search(self):
        class MyTrialShortNamer(TrialShortNamer):
            DEFAULTS = {"a": 0, "b": 0}

        def hp_space(trial):
            return {}

        def model_init(trial):
            if trial is not None:
                a = trial.suggest_int("a", -4, 4)
                b = trial.suggest_int("b", -4, 4)
            else:
                a = 0
                b = 0
            config = RegressionModelConfig(a=a, b=b, double_output=False)

            return RegressionPreTrainedModel(config).to(torch_device)

        def hp_name(trial):
            return MyTrialShortNamer.shortname(trial.params)

        def compute_objective(metrics: dict[str, float]) -> list[float]:
            return metrics["eval_loss"], metrics["eval_accuracy"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = get_regression_trainer(
                output_dir=tmp_dir,
                learning_rate=0.1,
                logging_steps=1,
                eval_strategy=IntervalStrategy.EPOCH,
                save_strategy=IntervalStrategy.EPOCH,
                num_train_epochs=10,
                disable_tqdm=True,
                load_best_model_at_end=True,
                run_name="test",
                model_init=model_init,
                compute_metrics=AlmostAccuracy(),
            )
            trainer.hyperparameter_search(
                direction=["minimize", "maximize"],
                hp_space=hp_space,
                hp_name=hp_name,
                n_trials=4,
                compute_objective=compute_objective,
            )


@require_torch
@require_optuna
class TrainerHyperParameterOptunaIntegrationTestWithFullEval(unittest.TestCase):
    def test_hyperparameter_search(self):
        def hp_space(trial):
            return {}

        def model_init(trial):
            if trial is not None:
                a = trial.suggest_int("a", -4, 4)
                b = trial.suggest_int("b", -4, 4)
            else:
                a = 0
                b = 0
            config = RegressionModelConfig(a=a, b=b, double_output=False)

            return RegressionPreTrainedModel(config).to(torch_device)

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = get_regression_trainer(
                output_dir=tmp_dir,
                disable_tqdm=True,
                model_init=model_init,
                fp16_full_eval=True,
            )
            trainer.hyperparameter_search(
                direction="minimize",
                hp_space=hp_space,
                n_trials=2,
            )


@require_torch
@require_ray
@unittest.skip("don't work because of a serialization issue")
class TrainerHyperParameterRayIntegrationTest(unittest.TestCase):
    def setUp(self):
        args = TrainingArguments("..")
        self.n_epochs = args.num_train_epochs
        self.batch_size = args.train_batch_size

    def ray_hyperparameter_search(self):
        class MyTrialShortNamer(TrialShortNamer):
            DEFAULTS = {"a": 0, "b": 0}

        def hp_space(trial):
            from ray import tune

            return {
                "a": tune.randint(-4, 4),
                "b": tune.randint(-4, 4),
            }

        def model_init(config):
            if config is None:
                a = 0
                b = 0
            else:
                a = config["a"]
                b = config["b"]
            model_config = RegressionModelConfig(a=a, b=b, double_output=False)

            return RegressionPreTrainedModel(model_config).to(torch_device)

        def hp_name(params):
            return MyTrialShortNamer.shortname(params)

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = get_regression_trainer(
                output_dir=tmp_dir,
                learning_rate=0.1,
                logging_steps=1,
                eval_strategy=IntervalStrategy.EPOCH,
                save_strategy=IntervalStrategy.EPOCH,
                num_train_epochs=4,
                disable_tqdm=True,
                load_best_model_at_end=True,
                run_name="test",
                model_init=model_init,
            )
            trainer.hyperparameter_search(
                direction="minimize", hp_space=hp_space, hp_name=hp_name, backend="ray", n_trials=4
            )

    def test_hyperparameter_search(self):
        self.ray_hyperparameter_search()

    def test_hyperparameter_search_ray_client(self):
        import ray
        from ray.util.client.ray_client_helpers import ray_start_client_server

        with ray_start_client_server():
            assert ray.util.client.ray.is_connected()
            self.ray_hyperparameter_search()


@require_torch
@require_wandb
class TrainerHyperParameterWandbIntegrationTest(unittest.TestCase):
    def setUp(self):
        args = TrainingArguments("..")
        self.n_epochs = args.num_train_epochs
        self.batch_size = args.train_batch_size

    def test_hyperparameter_search(self):
        def hp_space(trial):
            return {
                "method": "random",
                "metric": {},
                "parameters": {
                    "a": {"distribution": "uniform", "min": 1e-6, "max": 1e-4},
                    "b": {"distribution": "int_uniform", "min": 1, "max": 6},
                },
            }

        def model_init(config):
            if config is None:
                a = 0
                b = 0
            else:
                a = config["a"]
                b = config["b"]
            model_config = RegressionModelConfig(a=a, b=b, double_output=False)

            return RegressionPreTrainedModel(model_config).to(torch_device)

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = get_regression_trainer(
                output_dir=tmp_dir,
                learning_rate=0.1,
                logging_steps=1,
                eval_strategy=IntervalStrategy.EPOCH,
                save_strategy=IntervalStrategy.EPOCH,
                num_train_epochs=4,
                disable_tqdm=True,
                load_best_model_at_end=True,
                run_name="test",
                model_init=model_init,
            )
            sweep_kwargs = {
                "direction": "minimize",
                "hp_space": hp_space,
                "backend": "wandb",
                "n_trials": 4,
            }
            best_run = trainer.hyperparameter_search(**sweep_kwargs)

            self.assertIsNotNone(best_run.run_id)
            self.assertIsNotNone(best_run.run_summary)
            hp_keys = set(best_run.hyperparameters.keys())
            self.assertSetEqual(hp_keys, {"a", "b", "assignments", "metric"})

            # pretend restarting the process purged the environ
            import os

            del os.environ["WANDB_ENTITY"]
            del os.environ["WANDB_PROJECT"]
            sweep_kwargs["sweep_id"] = best_run.run_summary
            updated_best_run = trainer.hyperparameter_search(**sweep_kwargs)

            self.assertIsNotNone(updated_best_run.run_id)
            self.assertEqual(updated_best_run.run_summary, best_run.run_summary)
            updated_hp_keys = set(updated_best_run.hyperparameters.keys())
            self.assertSetEqual(updated_hp_keys, {"a", "b", "assignments", "metric"})


class HyperParameterSearchBackendsTest(unittest.TestCase):
    def test_hyperparameter_search_backends(self):
        self.assertEqual(
            list(ALL_HYPERPARAMETER_SEARCH_BACKENDS.keys()),
            list(HPSearchBackend),
        )


@require_torch
class TrainerHyperParameterSearchSetupTest(unittest.TestCase):
    """
    Regression tests for `_hp_search_setup` truncating fractional values sampled for
    `float` fields: `warmup_steps` accepts a float in [0, 1) as a ratio of the total
    number of steps, but its default is the int `0`, which used to turn a sampled
    0.25 into 0 during hyperparameter search. The backends are stubbed at the
    `_hp_search_setup` level, so neither Optuna, Ray nor W&B need to be installed.
    """

    def _make_trainer(self, tmp_dir, backend, hp_space=None):
        trainer = get_regression_trainer(output_dir=tmp_dir, disable_tqdm=True)
        trainer.hp_search_backend = backend
        if hp_space is not None:
            trainer.hp_space = hp_space
        return trainer

    def test_hp_search_setup_fractional_warmup_steps_optuna(self):
        class FakeTrial:
            params = {"warmup_steps": 0.25}

        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = self._make_trainer(
                tmp_dir, HPSearchBackend.OPTUNA, hp_space=lambda trial: {"warmup_steps": 0.25}
            )
            trainer._hp_search_setup(FakeTrial())
            self.assertEqual(trainer.args.warmup_steps, 0.25)
            # 0.25 is a ratio: 3 warmup steps out of 10, not 0.
            self.assertEqual(trainer.args.get_warmup_steps(10), 3)

    def test_hp_search_setup_fractional_warmup_steps_ray(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = self._make_trainer(tmp_dir, HPSearchBackend.RAY)
            trainer._hp_search_setup({"warmup_steps": 0.25})
            self.assertEqual(trainer.args.warmup_steps, 0.25)
            self.assertEqual(trainer.args.get_warmup_steps(10), 3)

    def test_hp_search_setup_fractional_warmup_steps_wandb(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainer = self._make_trainer(tmp_dir, HPSearchBackend.WANDB)
            trainer._hp_search_setup({"warmup_steps": 0.25})
            self.assertEqual(trainer.args.warmup_steps, 0.25)
            self.assertEqual(trainer.args.get_warmup_steps(10), 3)

    def test_hp_search_setup_fractional_warmup_steps_from_integer_value(self):
        # Case raised by hxaxd on #52463: starting from an integer value
        # (warmup_steps=2), a sampled 0.25 must still be preserved as a ratio.
        # Changing the default to 0.0 would not fix this: the cast follows the
        # type of the *current* value, so an int current value would truncate
        # the float sample to 0 just the same.
        class FakeTrial:
            params = {"warmup_steps": 0.25}

        trials = {
            HPSearchBackend.OPTUNA: (FakeTrial(), lambda trial: {"warmup_steps": 0.25}),
            HPSearchBackend.RAY: ({"warmup_steps": 0.25}, None),
            HPSearchBackend.WANDB: ({"warmup_steps": 0.25}, None),
        }
        for backend, (trial, hp_space) in trials.items():
            with tempfile.TemporaryDirectory() as tmp_dir:
                trainer = self._make_trainer(tmp_dir, backend, hp_space=hp_space)
                trainer.args.warmup_steps = 2
                trainer._hp_search_setup(trial)
                self.assertEqual(trainer.args.warmup_steps, 0.25)
                # 0.25 is a ratio: 3 warmup steps out of 10, not 0.
                self.assertEqual(trainer.args.get_warmup_steps(10), 3)

    def test_hp_search_setup_integer_warmup_steps(self):
        # An integer sample keeps its absolute-step semantics on every backend.
        class FakeTrial:
            params = {"warmup_steps": 2}

        trials = {
            HPSearchBackend.OPTUNA: (FakeTrial(), lambda trial: {"warmup_steps": 2}),
            HPSearchBackend.RAY: ({"warmup_steps": 2}, None),
            HPSearchBackend.WANDB: ({"warmup_steps": 2}, None),
        }
        for backend, (trial, hp_space) in trials.items():
            with tempfile.TemporaryDirectory() as tmp_dir:
                trainer = self._make_trainer(tmp_dir, backend, hp_space=hp_space)
                trainer._hp_search_setup(trial)
                self.assertEqual(trainer.args.warmup_steps, 2)
                self.assertEqual(trainer.args.get_warmup_steps(10), 2)
