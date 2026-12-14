"""Typed configuration schemas loaded from YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class TierSpec(BaseModel):
    description: str


class AssetSpec(BaseModel):
    ticker: str
    name: str
    tier: str
    role: Literal[
        "tradable_optics",
        "anchor",
        "benchmark_hedge",
        "regime_indicator",
        "catalyst_only",
    ]
    is_tradable: bool = False
    is_anchor: bool = False
    is_catalyst: bool = False
    pit_start_date: str
    borrow_tier: str = "gc"
    liquidity_tier: str = "large_cap"
    notes: str = ""
    regime_break_date: str | None = None


class UniverseConfig(BaseModel):
    universe_name: str
    default_start_date: str = "2018-01-01"
    min_warmup_trading_days: int = 63
    min_trailing_adv_usd: float = 10_000_000.0
    min_nominal_price_usd: float = 3.0
    tiers: dict[str, TierSpec]
    borrow_rates_annual: dict[str, float]
    spread_floor_bps: dict[str, float]
    assets: list[AssetSpec]

    @property
    def all_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets]

    @property
    def tradable_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets if a.is_tradable]

    @property
    def anchor_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets if a.is_anchor]

    @property
    def catalyst_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets if a.is_catalyst]

    @property
    def hedge_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets if a.role == "benchmark_hedge"]

    def asset_map(self) -> dict[str, AssetSpec]:
        return {a.ticker: a for a in self.assets}


class DataConfig(BaseModel):
    provider: str = "yfinance"
    cache_dir: str = "data/processed"
    start_date: str = "2018-01-01"
    end_date: str | None = None
    intraday_interval: str = "15m"
    intraday_period: str = "60d"
    in_sample_end: str = "2022-12-31"


class FactorModelConfig(BaseModel):
    factors: list[str] = Field(default_factory=lambda: ["SMH", "QQQ"])
    method: Literal["ols", "kalman"] = "kalman"
    ols_window: int = 63
    kalman_process_noise: float = 0.0005
    kalman_obs_noise: float = 0.0010


class LeadLagConfig(BaseModel):
    anchors: list[str] = Field(default_factory=lambda: ["NVDA", "AVGO", "SMH"])
    shock_window: int = 21
    shock_z_threshold: float = 1.0
    holding_horizon_days: int = 3
    signal_decay_halflife: float = 2.0
    sign_mode: Literal["empirical_wf", "continuation", "reversion"] = "empirical_wf"


class RelativeValueConfig(BaseModel):
    residual_lookback: int = 42
    zscore_window: int = 63
    entry_z: float = 0.75
    max_z: float = 3.0
    ou_window: int = 63
    max_ou_halflife: float = 35.0
    signal_ema_halflife: float = 5.0
    tier_neutral: bool = True
    kalman_hedge: bool = True


class PCABenchmarkConfig(BaseModel):
    n_components: int = 2
    rolling_window: int = 63
    zscore_window: int = 42


class RegimeOverlayConfig(BaseModel):
    enabled: bool = True
    vix_high_threshold: float = 28.0
    vix_high_scale: float = 0.50
    earnings_blackout_before: int = 1
    earnings_blackout_after: int = 1
    earnings_scale: float = 0.0


class BlendWeightsConfig(BaseModel):
    relative_value: float = 0.80
    lead_lag: float = 0.20


class SignalsConfig(BaseModel):
    factor_model: FactorModelConfig = Field(default_factory=FactorModelConfig)
    lead_lag: LeadLagConfig = Field(default_factory=LeadLagConfig)
    relative_value: RelativeValueConfig = Field(default_factory=RelativeValueConfig)
    pca_benchmark: PCABenchmarkConfig = Field(default_factory=PCABenchmarkConfig)
    regime_overlay: RegimeOverlayConfig = Field(default_factory=RegimeOverlayConfig)
    blend_weights: BlendWeightsConfig = Field(default_factory=BlendWeightsConfig)


class PortfolioConfig(BaseModel):
    nav_usd: float = 10_000_000.0
    target_annual_vol: float = 0.10
    vol_lookback: int = 42
    max_gross_leverage: float = 2.0
    max_single_name_weight: float = 0.15
    max_tier_net_weight: float = 0.25
    neutralize_factors: list[str] = Field(default_factory=lambda: ["SMH", "QQQ"])
    use_etf_hedge_leg: bool = True
    rebalance_deadband: float = 0.030
    rebalance_every_n_days: int = 5
    drawdown_throttle_start: float = 0.12
    drawdown_throttle_max: float = 0.25


class ExecutionConfig(BaseModel):
    fill_price_mode: Literal["next_open", "next_vwap", "next_close"] = "next_open"
    execution_mode: Literal["aggressive", "passive"] = "aggressive"
    use_corwin_schultz_spread: bool = True
    corwin_schultz_window: int = 21
    impact_coeff: float = 0.15
    passive_spread_capture: float = 0.50
    passive_adverse_selection_bps: float = 3.0
    commission_bps: float = 0.5


class ExperimentConfig(BaseModel):
    experiment_name: str = "ai_optics_rv_leadlag_v1"
    random_seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)


def load_universe_config(path: str | Path = "configs/universe.yaml") -> UniverseConfig:
    """Load and validate universe YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return UniverseConfig.model_validate(raw)


def load_experiment_config(
    path: str | Path = "configs/experiment_default.yaml",
) -> ExperimentConfig:
    """Load and validate experiment YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)
