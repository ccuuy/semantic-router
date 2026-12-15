"""Request-prefix benefit estimates from SR-observed vLLM Router receipts.

No resident-cache or worker-placement claim is made. The estimated distribution
is over native Router placement, conditional on deployment, policy and age.
Only HMAC prefix identifiers and numerical observations remain in the store.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

MAX_SCOPE_FIELD = 512
MIN_QUANTILE_SAMPLES = 20
MIN_PREFILL_SPAN = 64
MAX_MS_PER_TOKEN = 1000
MIN_R2 = 0.5
MAX_BLOCK_SIZE = 256


@dataclass(frozen=True)
class Scope:
    tenant: str
    model: str
    deployment: str
    preparation: str
    policy: str

    def validate(self):
        if any(
            not isinstance(v, str) or not v.strip() or len(v) > MAX_SCOPE_FIELD
            for v in asdict(self).values()
        ):
            raise ValueError("Every scope field must be a nonempty bounded string")


@dataclass(frozen=True)
class Forecast:
    prediction_id: str
    status: str
    reason: str
    model: str
    prompt_tokens: int
    matched_prefix_tokens: int
    expected_cached_tokens: float | None
    cached_tokens_lower: float | None
    cached_tokens_upper: float | None
    expected_cached_tokens_lower: float | None
    expected_cached_tokens_upper: float | None
    probability_of_reuse: float | None
    support: int
    prefix_age_seconds: float | None
    saved_prefill_ms: float | None
    saved_prefill_ms_lower: float | None
    calibration_support: int
    calibration_r2: float | None
    source: str = "sr_observed_token_prefix_and_native_router_receipts"
    resident_cache_verified: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class _Prefix:
    completed_at: float


@dataclass
class _Ticket:
    scope_key: str
    prefix_keys: tuple[str, ...]
    tokens: int
    matched: int
    bucket: tuple[str, int, int]
    started: float
    forecast: Forecast


class _Reuse:
    def __init__(self, window: int):
        self.samples = deque(maxlen=window)
        self.updated_at = 0.0

    def estimate(self):
        n = len(self.samples)
        if not n:
            return None
        hits = sum(hit for hit, _ in self.samples)
        # Beta(1,1) regularizes cold/always-hit windows. Wilson's probability
        # interval is complemented by conditional-fraction sampling error.
        probability = (hits + 1) / (n + 2)
        z = 1.96
        p = hits / n
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        fractions = [fraction for hit, fraction in self.samples if hit]
        if fractions:
            mean = sum(fractions) / len(fractions)
            # Include uncertainty even for identical fractional observations.
            error = min(
                1.0,
                z
                * math.sqrt(
                    (sum((x - mean) ** 2 for x in fractions) + 0.25)
                    / max(len(fractions), 1)
                )
                / math.sqrt(len(fractions)),
            )
        else:
            mean, error = 0.5, 0.5
        # The next request may miss entirely. These are predictive quantiles,
        # distinct from confidence bounds on the conditional mean below.
        values = sorted(fraction for _, fraction in self.samples)
        predictive_low = (
            0.0 if len(values) < MIN_QUANTILE_SAMPLES else values[int(0.025 * (n - 1))]
        )
        predictive_high = (
            1.0
            if len(values) < MIN_QUANTILE_SAMPLES
            else values[math.ceil(0.975 * (n - 1))]
        )
        return (
            probability,
            probability * mean,
            max(0.0, center - radius) * max(0.0, mean - error),
            min(1.0, center + radius) * min(1.0, mean + error),
            n,
            predictive_low,
            predictive_high,
        )


class _Prefill:
    def __init__(self, window: int):
        self.samples = deque(maxlen=window)
        self.updated_at = 0.0

    def fit(self, min_samples: int):
        n = len(self.samples)
        if n < min_samples:
            return None
        xs = [x for x, _ in self.samples]
        ys = [y for _, y in self.samples]
        xbar, ybar = sum(xs) / n, sum(ys) / n
        sxx = sum((x - xbar) ** 2 for x in xs)
        if sxx < 1 or max(xs) - min(xs) < MIN_PREFILL_SPAN:
            return None
        slope = sum((x - xbar) * (y - ybar) for x, y in self.samples) / sxx
        if not 0 < slope <= MAX_MS_PER_TOKEN:
            return None
        intercept = ybar - slope * xbar
        residual = sum((y - intercept - slope * x) ** 2 for x, y in self.samples)
        syy = sum((y - ybar) ** 2 for y in ys)
        r2 = max(0.0, 1 - residual / syy) if syy else 0.0
        if r2 < MIN_R2:
            return None
        error = 1.96 * math.sqrt(residual / max(n - 2, 1) / sxx)
        return slope, max(0.0, slope - error), n, r2


class Predictor:
    """A bounded, thread-safe predictor; predictions learn only on settlement.

    A successful cold prefill creates *potential* prefix evidence; it does not
    prove future residency. Retention is learned from subsequent predictions'
    actual cached-token receipts, including native Router misses/evictions.
    """

    def __init__(
        self,
        *,
        block_size=16,
        ttl_seconds=60.0,
        max_prefixes=8192,
        max_pending=256,
        max_scopes=128,
        window=128,
        min_support=6,
        min_calibration=8,
        clock: Callable[[], float] = time.monotonic,
        secret: bytes | None = None,
    ):
        if (
            type(block_size) is not int
            or block_size < 1
            or block_size > MAX_BLOCK_SIZE
            or type(ttl_seconds) not in (int, float)
            or not math.isfinite(ttl_seconds)
            or ttl_seconds <= 0
            or any(
                type(v) is not int or v < 1
                for v in (
                    max_prefixes,
                    max_pending,
                    max_scopes,
                    window,
                    min_support,
                    min_calibration,
                )
            )
        ):
            raise ValueError("Invalid predictor limits")
        self.block_size, self.ttl = block_size, ttl_seconds
        self.max_prefixes, self.max_pending = max_prefixes, max_pending
        self.max_scopes, self.window = max_scopes, window
        self.min_support, self.min_calibration = min_support, min_calibration
        self.clock = clock
        self.secret = secret or secrets.token_bytes(32)
        self._prefixes: OrderedDict[str, _Prefix] = OrderedDict()
        self._pending: OrderedDict[str, _Ticket] = OrderedDict()
        self._reuse: OrderedDict[tuple[str, int, int], _Reuse] = OrderedDict()
        self._prefill: OrderedDict[tuple[str, int], _Prefill] = OrderedDict()
        self._errors = deque(maxlen=window)
        self._lock = threading.RLock()
        self._learning = True

    def _mac(self, value: bytes) -> str:
        return hmac.new(self.secret, value, hashlib.sha256).hexdigest()

    def _scope(self, scope):

        scope.validate()
        return self._mac(json.dumps(asdict(scope), sort_keys=True).encode())

    def _keys(self, scope_key: str, tokens: Iterable[int]):
        chain = bytes.fromhex(scope_key)
        block, keys, count = [], [], 0
        for token in tokens:
            if type(token) is not int or token < 0 or token > 2**32 - 1:
                raise ValueError("Token IDs must be nonnegative uint32 values")
            count += 1
            if count > self.max_prefixes * self.block_size:
                raise ValueError("Request exceeds bounded prefix capacity")
            block.append(token)
            if len(block) == self.block_size:
                packed = b"".join(x.to_bytes(4, "big") for x in block)
                chain = hmac.new(self.secret, chain + packed, hashlib.sha256).digest()
                keys.append(chain.hex())
                block.clear()
        if not count:
            raise ValueError("Prepared input tokens must not be empty")
        return tuple(keys), count

    @staticmethod
    def _age_bucket(age):
        return next((i for i, bound in enumerate((1, 5, 30, 120)) if age <= bound), 4)

    def _expire(self, now):
        # Recency is written on settlement only, not renewed on prediction.
        for key in [
            k for k, v in self._prefixes.items() if now - v.completed_at > self.ttl
        ]:
            del self._prefixes[key]
        for key in [k for k, v in self._pending.items() if now - v.started > self.ttl]:
            del self._pending[key]
        for store in (self._reuse, self._prefill):
            for key in [k for k, v in store.items() if now - v.updated_at > self.ttl]:
                del store[key]

    def predict(
        self, scope: Scope, tokens: Iterable[int], *, remember=True
    ) -> Forecast:
        scope_key = self._scope(scope)
        keys, count = self._keys(scope_key, tokens)
        with self._lock:
            now = self.clock()
            self._expire(now)
            matched, age = 0, None
            for index, key in enumerate(keys):
                prefix = self._prefixes.get(key)
                if prefix is None:
                    break
                matched = (index + 1) * self.block_size
                age = now - prefix.completed_at
            bucket = (scope_key, self._age_bucket(age or 0), matched.bit_length())
            stat = self._reuse.get(bucket)
            estimate = stat.estimate() if stat else None
            expected = low = high = probability = pred_low = pred_high = None
            support = 0
            status, reason = "unknown", "unobserved_prefix"
            if matched:
                status, reason = "warming", "insufficient_matched_receipts"
                if estimate:
                    probability, fraction, lower, upper, support, pl, ph = estimate
                    expected, low, high = (
                        matched * fraction,
                        matched * lower,
                        matched * upper,
                    )
                    pred_low, pred_high = matched * pl, matched * ph
                    if support >= self.min_support:
                        status, reason = "available", "empirical_native_router_reuse"
            # A fit is length-stratified and includes only explicitly queue-free
            # isolated observations, never arbitrary TTFT polluted by load.
            calibration = self._prefill.get((scope_key, count.bit_length()))
            fit = calibration.fit(self.min_calibration) if calibration else None
            saved = saved_low = None
            if fit and expected is not None:
                saved, saved_low = expected * fit[0], low * fit[1]
            identifier = secrets.token_hex(16)
            forecast = Forecast(
                identifier,
                status,
                reason,
                scope.model,
                count,
                matched,
                expected,
                pred_low,
                pred_high,
                low,
                high,
                probability,
                support,
                age,
                saved,
                saved_low,
                fit[2] if fit else 0,
                fit[3] if fit else None,
            )
            if remember:
                self._pending[identifier] = _Ticket(
                    scope_key, keys, count, matched, bucket, now, forecast
                )
                while len(self._pending) > self.max_pending:
                    self._pending.popitem(last=False)
            return forecast

    def observe(
        self,
        prediction_id: str,
        *,
        prompt_tokens: int | None,
        cached_tokens: int | None,
        success=True,
        preparation_verified=False,
        ttft_ms: float | None = None,
        isolated=False,
        queue_depth: int | None = None,
    ) -> dict:
        with self._lock:
            now = self.clock()
            ticket = self._pending.pop(prediction_id, None)
            if ticket is None:
                return {
                    "accepted": False,
                    "reason": "unknown_or_already_settled_prediction",
                }
            if not success:
                return {"accepted": False, "reason": "failed_or_incomplete_response"}
            if now - ticket.started > self.ttl:
                return {"accepted": False, "reason": "expired_prediction"}
            if (
                type(prompt_tokens) is not int
                or type(cached_tokens) is not int
                or prompt_tokens <= 0
                or not 0 <= cached_tokens <= prompt_tokens
            ):
                return {
                    "accepted": False,
                    "reason": "missing_or_invalid_authoritative_usage",
                }
            if not preparation_verified or prompt_tokens != ticket.tokens:
                return {"accepted": False, "reason": "preparation_mismatch"}
            if ticket.matched and self._learning:
                statistic = self._reuse.setdefault(ticket.bucket, _Reuse(self.window))
                statistic.samples.append(
                    (
                        cached_tokens > 0,
                        min(cached_tokens, ticket.matched) / ticket.matched,
                    )
                )
                statistic.updated_at = now
                self._reuse.move_to_end(ticket.bucket)
            # Do not retain a model's last block: engines commonly keep one
            # token to recompute logits; block allocation is not a guarantee.
            retained = max(0, (prompt_tokens - 1) // self.block_size)
            for key in ticket.prefix_keys[:retained]:
                self._prefixes[key] = _Prefix(now)
                self._prefixes.move_to_end(key)
            while len(self._prefixes) > self.max_prefixes:
                self._prefixes.popitem(last=False)
            if (
                self._learning
                and isolated
                and queue_depth == 0
                and ttft_ms is not None
                and math.isfinite(ttft_ms)
                and ttft_ms > 0
            ):
                key = (ticket.scope_key, prompt_tokens.bit_length())
                calibration = self._prefill.setdefault(key, _Prefill(self.window))
                calibration.samples.append((prompt_tokens - cached_tokens, ttft_ms))
                calibration.updated_at = now
                self._prefill.move_to_end(key)
            for store in (self._reuse, self._prefill):
                while len(store) > self.max_scopes * 32:
                    store.popitem(last=False)
            predicted = ticket.forecast.expected_cached_tokens
            error = None if predicted is None else abs(predicted - cached_tokens)
            if error is not None:
                self._errors.append(error)
            return {
                "accepted": True,
                "reason": "authoritative_request_receipt",
                "learning": self._learning,
                "predicted_cached_tokens": predicted,
                "actual_cached_tokens": cached_tokens,
                "absolute_token_error": error,
            }

    def forget(self, prediction_id):
        with self._lock:
            self._pending.pop(prediction_id, None)

    def set_learning(self, enabled: bool):
        if type(enabled) is not bool:
            raise ValueError("Learning flag must be boolean")
        with self._lock:
            self._learning = enabled

    def reset(self):
        with self._lock:
            for store in (
                self._prefixes,
                self._pending,
                self._reuse,
                self._prefill,
                self._errors,
            ):
                store.clear()
            self._learning = True

    def stats(self):
        with self._lock:
            self._expire(self.clock())
            return {
                "learning": self._learning,
                "prefixes": len(self._prefixes),
                "pending": len(self._pending),
                "reuse_buckets": len(self._reuse),
                "calibration_buckets": len(self._prefill),
                "evaluated_predictions": len(self._errors),
                "mean_absolute_token_error": (
                    sum(self._errors) / len(self._errors) if self._errors else None
                ),
            }
