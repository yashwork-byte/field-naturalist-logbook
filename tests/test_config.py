from field_logbook.config import FineTuningConfig


def test_loads_450m_yaml_and_autonames_experiment():
    c = FineTuningConfig.from_yaml("LFM2.5-VL-450M.yaml")
    assert c.model_name == "LiquidAI/LFM2.5-VL-450M"
    assert c.use_peft is True
    assert "q_proj" in c.lora_target_modules
    assert c.cub_archive_url.endswith("CUB_200_2011.tgz?download=1")
    assert c.wandb_experiment_name and c.wandb_experiment_name.startswith("LFM2.5-VL-450M-")
