"""Futures contract codes, parametric expiry rules and the :class:`ContractSpec` that describes a product.

Contract codes are ``<ROOT><MONTH><YY>`` with a two-digit year (``ZSF27``, ``KCH27``, ``SJCF27``). Nothing here knows
any particular product: every root, listing, expiry rule, unit and provider symbol comes from a :class:`ContractSpec`,
which :mod:`commodities_quant.instruments` builds from ``instruments.toml`` and ``config.toml``.
"""

from __future__ import annotations

import calendar as _calendar
import datetime as dt
import functools
import re
import string
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, get_args

from commodities_quant.calendars import CALENDARS
from commodities_quant.errors import ConfigError, ContractError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

MONTH_CODES: Mapping[int, str] = MappingProxyType(dict(enumerate("FGHJKMNQUVXZ", start=1)))
CODE_MONTHS: Mapping[str, int] = MappingProxyType({v: k for k, v in MONTH_CODES.items()})

RuleKind = Literal["business_days_before", "business_days_before_month_end", "day_of_month"]
RULE_KINDS: frozenset[str] = frozenset(get_args(RuleKind))
#: Fields a provider symbol template may use.
TEMPLATE_FIELDS: frozenset[str] = frozenset({"root", "month", "yy", "yyyy", "code"})

_ROOT_RE = re.compile(r"^[A-Z][A-Z0-9]*$")
_MONTH_GROUP = "[" + "".join(MONTH_CODES.values()) + "]"
_CODE_LEN = 3  # month letter + two-digit year


@dataclass(frozen=True)
class ContractId:
    """Parsed futures contract identifier."""

    root: str
    year: int
    month: int

    @property
    def code(self) -> str:
        """Canonical code, e.g. ``ZSF27`` (two-digit year)."""
        return contract_code(self.root, self.year, self.month)


def contract_code(root: str, year: int, month: int) -> str:
    """Build a contract code with a two-digit year.

    Args:
        root: Product root, e.g. ``"ZS"``.
        year: Four-digit (or two-digit) year.
        month: Calendar month 1-12.

    Returns:
        Code such as ``"ZSF27"``.
    """
    return f"{root}{MONTH_CODES[month]}{year % 100:02d}"


def parse_code(code: str) -> ContractId:
    """Parse ``ZSF27`` into a :class:`ContractId` (years 00-99 map to 2000-2099).

    The root is everything before the last three characters (month letter + two-digit year), so roots of any
    length work (``KC``, ``SJC``, ``CCM``).

    Args:
        code: Contract code with a two-digit year.

    Returns:
        The parsed identifier.

    Raises:
        ContractError: If the code is malformed.
    """
    text = code.strip().upper()
    root, month, yy = text[:-_CODE_LEN], text[-_CODE_LEN:-2], text[-2:]
    if not _ROOT_RE.match(root) or month not in CODE_MONTHS or not (yy.isascii() and yy.isdigit()):
        raise ContractError(f"invalid contract code: {code!r} (expected <ROOT><MONTH><YY>, e.g. ZSF27)")
    return ContractId(root, 2000 + int(yy), CODE_MONTHS[month])


def same_month_previous_year(code: str) -> str:
    """Proxy contract used by the backfill: same delivery month, one year earlier.

    Args:
        code: Contract code, e.g. ``"ZSN29"``.

    Returns:
        ``"ZSN28"`` for ``"ZSN29"``.
    """
    cid = parse_code(code)
    return contract_code(cid.root, cid.year - 1, cid.month)


def parse_months(text: object) -> tuple[int, ...]:
    """Parse a listing such as ``"FHKNQUX"`` into calendar months.

    Args:
        text: Month codes in calendar order, each at most once.

    Returns:
        Months 1-12, ascending.

    Raises:
        ConfigError: If ``text`` is not a non-empty string of distinct month codes in calendar order.
    """
    if not isinstance(text, str) or not text:
        raise ConfigError(f"months must be a non-empty string of month codes, got {text!r}")
    letters = text.upper()
    if any(c not in CODE_MONTHS for c in letters):
        raise ConfigError(f"invalid month code in {text!r} (valid: {''.join(MONTH_CODES.values())})")
    months = tuple(CODE_MONTHS[c] for c in letters)
    if list(months) != sorted(set(months)):
        raise ConfigError(f"months {text!r} must be distinct and in calendar order")
    return months


@dataclass(frozen=True)
class ExpiryRule:
    """Parametric last-trading-day rule, evaluated on the instrument's calendar.

    Kinds (``month`` is the contract month shifted by ``month_offset``):

    * ``business_days_before``: the ``n``-th session strictly before day ``day`` of ``month``; ``n_if_holiday``
      replaces ``n`` when that day is not a session (NYMEX crude: 3, or 4 if the 25th is closed).
    * ``business_days_before_month_end``: the last session of ``month``, then ``n`` sessions back (``n = 0`` is the
      last session).
    * ``day_of_month``: day ``day`` of ``month``, moved forward to the next session if it has none.
    """

    kind: RuleKind
    day: int = 1
    n: int = 0
    month_offset: int = 0
    n_if_holiday: int | None = None

    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ConfigError: On an unknown kind or out-of-range parameter.
        """
        if self.kind not in RULE_KINDS:
            raise ConfigError(f"unknown expiry rule {self.kind!r} (valid: {sorted(RULE_KINDS)})")
        if not 1 <= self.day <= 31:
            raise ConfigError(f"expiry rule day must be 1-31, got {self.day}")
        if self.n < 0 or (self.n_if_holiday is not None and self.n_if_holiday < 0):
            raise ConfigError("expiry rule session counts must be >= 0")
        if (
            self.kind == "business_days_before"
            and min(self.n, self.n if self.n_if_holiday is None else self.n_if_holiday) < 1
        ):
            raise ConfigError("business_days_before needs n >= 1")
        if abs(self.month_offset) > 12:
            raise ConfigError(f"expiry rule month_offset must be within +-12, got {self.month_offset}")


@dataclass(frozen=True)
class RollRule:
    """When a position leaves a contract: at the close of its roll date.

    Exactly one of ``rule`` (any :class:`ExpiryRule` kind, evaluated on the contract's month) or ``before_expiry``
    (``n`` sessions before the contract's last trading day; ``0`` holds it to expiry) is set.
    """

    rule: ExpiryRule | None = None
    before_expiry: int | None = None

    def __post_init__(self) -> None:
        """Validate that exactly one form is given.

        Raises:
            ConfigError: When both or neither are set, or ``before_expiry`` is negative.
        """
        if (self.rule is None) == (self.before_expiry is None):
            raise ConfigError("roll needs exactly one of a rule or before_expiry")
        if self.before_expiry is not None and self.before_expiry < 0:
            raise ConfigError(f"roll before_expiry must be >= 0, got {self.before_expiry}")


#: Roll used when an instrument has no ``roll`` key: five sessions before the last trading day.
DEFAULT_ROLL = RollRule(before_expiry=5)
#: Contract years over which every roll date is checked against its expiry when a spec is built (no clock).
ROLL_CHECK_YEARS = range(2020, 2036)


def _session_predicate(calendar: str) -> Callable[[dt.date], bool]:
    try:
        return CALENDARS[calendar]
    except KeyError:
        raise ConfigError(f"unknown calendar {calendar!r} (valid: {sorted(CALENDARS)})") from None


def _shift_month(year: int, month: int, offset: int) -> tuple[int, int]:
    index = year * 12 + month - 1 + offset
    return index // 12, index % 12 + 1


def _sessions_back(day: dt.date, n: int, is_session: Callable[[dt.date], bool]) -> dt.date:
    found = 0
    while found < n:
        day -= dt.timedelta(days=1)
        if is_session(day):
            found += 1
    return day


@functools.cache
def expiry_date(rule: ExpiryRule, calendar: str, year: int, month: int) -> dt.date:
    """Last trading day of the contract ``(year, month)`` under ``rule`` on ``calendar`` (cached).

    Args:
        rule: The expiry rule.
        calendar: Calendar name, a key of :data:`commodities_quant.calendars.CALENDARS`.
        year: Contract year (four digits).
        month: Contract month 1-12.

    Returns:
        The last trading date (``ConfigError`` if ``calendar`` is unknown).
    """
    is_session = _session_predicate(calendar)
    y, m = _shift_month(year, month, rule.month_offset)
    last = _calendar.monthrange(y, m)[1]
    if rule.kind == "business_days_before_month_end":
        day = dt.date(y, m, last)
        while not is_session(day):
            day -= dt.timedelta(days=1)
        return _sessions_back(day, rule.n, is_session)
    anchor = dt.date(y, m, min(rule.day, last))
    if rule.kind == "day_of_month":
        while not is_session(anchor):
            anchor += dt.timedelta(days=1)
        return anchor
    n = rule.n if rule.n_if_holiday is None or is_session(anchor) else rule.n_if_holiday
    return _sessions_back(anchor, n, is_session)


def _template_fields(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name is not None]


@dataclass(frozen=True)
class Mirror:
    """A cross-listing whose prices convert into this product's: ``price = mirror_price * factor``."""

    spec: ContractSpec
    factor: float
    tick: float | None = None


@dataclass(frozen=True)
class ContractSpec:
    """Everything the library knows about one product root; built from instrument metadata.

    Attributes:
        root: Product root used in contract codes (``ZS``).
        name: Human-readable name.
        exchange: Listing exchange (informational).
        calendar: Calendar name (``us``, ``b3``, ``weekdays``).
        months: Listed delivery months, ascending.
        expiry_rule: Last-trading-day rule.
        unit: Price unit (``USc/bu``).
        currency: Price currency.
        symbols: Provider name -> symbol template (``{root}{month}{yy}.CBT``).
        providers: Default provider order (first wins on conflicts).
        backfill: Whether the proxy backfill applies (needs a regular listing).
        position_prefix: Label prefix of constant positions (``SB`` -> ``SB01``); empty means the root.
        mirror: Optional cross-listing that can be converted into this product.
        roll: When positions leave each contract (:class:`RollRule`; default five sessions before expiry).
        roll_months: Months held by continuous series and carry (a subset of ``months``); empty means ``months``.
        cftc: CFTC contract market code of the Commitments of Traders report (empty: not covered).
        inventory: Name of its EIA stock series, see ``public_data.EIA_SERIES`` (empty: none).
        contract_size: Size of one contract in the quantity of :attr:`unit` (0: unknown).
    """

    root: str
    name: str
    exchange: str
    calendar: str
    months: tuple[int, ...]
    expiry_rule: ExpiryRule
    unit: str
    currency: str = "USD"
    symbols: Mapping[str, str] = field(default_factory=dict)
    providers: tuple[str, ...] = ()
    backfill: bool = True
    position_prefix: str = ""
    mirror: Mirror | None = None
    roll: RollRule = DEFAULT_ROLL
    roll_months: tuple[int, ...] = ()
    cftc: str = ""
    inventory: str = ""
    contract_size: float = 0.0

    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ConfigError: On an invalid root, calendar, listing or symbol template.
        """
        if not _ROOT_RE.match(self.root):
            raise ConfigError(f"invalid root {self.root!r} (upper-case letters and digits, starting with a letter)")
        _session_predicate(self.calendar)
        if not self.months or list(self.months) != sorted(set(self.months)) or not set(self.months) <= set(MONTH_CODES):
            raise ConfigError(f"{self.root}: months must be distinct calendar months in ascending order")
        for provider, template in self.symbols.items():
            _check_template(self.root, provider, template)
        object.__setattr__(self, "symbols", MappingProxyType(dict(self.symbols)))
        object.__setattr__(self, "providers", tuple(self.providers))
        if not self.position_prefix:
            object.__setattr__(self, "position_prefix", self.root)
        object.__setattr__(self, "roll_months", tuple(self.roll_months))
        if not set(self.roll_months) <= set(self.months) or list(self.roll_months) != sorted(set(self.roll_months)):
            raise ConfigError(f"{self.root}: roll_months must be distinct listed months in ascending order")
        for year in ROLL_CHECK_YEARS:
            for month in self.roll_cycle:
                code = self.code(year, month)
                if self.roll_date(code) > self.maturity(code):
                    raise ConfigError(f"{self.root}: roll of {code} falls after its expiry ({self.maturity(code)})")

    @property
    def roll_cycle(self) -> tuple[int, ...]:
        """Months held by continuous series: ``roll_months`` or, when empty, every listed month.

        Returns:
            Ascending months.
        """
        return self.roll_months or self.months

    def roll_date(self, code: str) -> dt.date:
        """Session at whose close a position leaves the contract ``code``.

        Args:
            code: Contract code of this root.

        Returns:
            The roll date (a session, on or before the contract's expiry).
        """
        cid = self.contract(code)
        if self.roll.rule is not None:
            return expiry_date(self.roll.rule, self.calendar, cid.year, cid.month)
        return _sessions_back(self.maturity(code), self.roll.before_expiry or 0, _session_predicate(self.calendar))

    def is_session(self, day: dt.date) -> bool:
        """Whether the instrument's exchange holds a session on ``day``.

        Args:
            day: Calendar date.

        Returns:
            True on sessions of :attr:`calendar`.
        """
        return CALENDARS[self.calendar](day)

    def expiry(self, year: int, month: int) -> dt.date:
        """Last trading day of the contract ``(year, month)``.

        Args:
            year: Four-digit year.
            month: Contract month 1-12.

        Returns:
            The last trading date.
        """
        return expiry_date(self.expiry_rule, self.calendar, year, month)

    def code(self, year: int, month: int) -> str:
        """Contract code of this root, e.g. ``ZSH27``.

        Args:
            year: Four-digit year.
            month: Contract month 1-12.

        Returns:
            The code.
        """
        return contract_code(self.root, year, month)

    def contract(self, code: str) -> ContractId:
        """Parse a code of this root.

        Args:
            code: Contract code.

        Returns:
            The parsed identifier.

        Raises:
            ContractError: If the code is malformed or belongs to another root.
        """
        cid = parse_code(code)
        if cid.root != self.root:
            raise ContractError(f"contract {code!r} is not a {self.root} contract (root {cid.root})")
        return cid

    def maturity(self, code: str) -> dt.date:
        """Maturity (last trading date) of a contract of this root.

        Args:
            code: Contract code, e.g. ``"ZSN29"``.

        Returns:
            The contract's last trading date.
        """
        cid = self.contract(code)
        return self.expiry(cid.year, cid.month)

    def symbol(self, provider: str, code: str) -> str | None:
        """Render the provider's symbol for a contract of this root.

        Args:
            provider: Provider name, a key of :attr:`symbols`.
            code: Contract code of this root.

        Returns:
            The provider symbol, or None if the spec has no template for ``provider``.
        """
        template = self.symbols.get(provider)
        if template is None:
            return None
        cid = self.contract(code)
        return template.format(
            root=self.root,
            month=MONTH_CODES[cid.month],
            yy=f"{cid.year % 100:02d}",
            yyyy=f"{cid.year:04d}",
            code=cid.code,
        )

    def symbol_pattern(self, provider: str) -> re.Pattern[str] | None:
        """Regex that fully matches the provider's symbols of this root (groups ``month`` and ``yy``/``yyyy``).

        Args:
            provider: Provider name, a key of :attr:`symbols`.

        Returns:
            The compiled pattern, or None if the spec has no template for ``provider``.
        """
        template = self.symbols.get(provider)
        if template is None:
            return None
        return _compile_template(self.root, template)

    def parse_symbol(self, provider: str, symbol: str) -> str | None:
        """Contract code of this root for a provider symbol, or None if the symbol is not one of this root's.

        Args:
            provider: Provider name.
            symbol: The provider's symbol (e.g. a B3 ticker).

        Returns:
            The contract code, or None.
        """
        pattern = self.symbol_pattern(provider)
        match = pattern.fullmatch(symbol) if pattern is not None else None
        if match is None:
            return None
        groups = match.groupdict()
        year = int(groups["yyyy"]) if groups.get("yyyy") else 2000 + int(groups["yy"])
        return self.code(year, CODE_MONTHS[groups["month"]])


def _check_template(root: str, provider: str, template: object) -> None:
    if not isinstance(template, str):
        raise ConfigError(f"{root}: symbol template for {provider!r} must be a string")
    try:
        names = _template_fields(template)
    except ValueError as exc:
        raise ConfigError(f"{root}: invalid symbol template {template!r}: {exc}") from None
    unknown = set(names) - TEMPLATE_FIELDS
    if unknown:
        raise ConfigError(f"{root}: unknown field(s) {sorted(unknown)} in template {template!r}")
    has_code = "code" in names
    if not has_code and not ("month" in names and ({"yy", "yyyy"} & set(names))):
        raise ConfigError(f"{root}: template {template!r} needs {{code}} or {{month}} with {{yy}}/{{yyyy}}")


@functools.cache
def _compile_template(root: str, template: str) -> re.Pattern[str]:
    seen: set[str] = set()

    def group(name: str, pattern: str) -> str:
        if name in seen:
            return f"(?P={name})"
        seen.add(name)
        return f"(?P<{name}>{pattern})"

    parts: list[str] = []
    for literal, name, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if name == "root":
            parts.append(re.escape(root))
        elif name == "code":
            parts.append(re.escape(root) + group("month", _MONTH_GROUP) + group("yy", r"\d{2}"))
        elif name == "month":
            parts.append(group("month", _MONTH_GROUP))
        elif name == "yy":
            parts.append(group("yy", r"\d{2}"))
        elif name == "yyyy":
            parts.append(group("yyyy", r"\d{4}"))
    return re.compile("".join(parts))


def listed_contracts(base_date: dt.date, n: int, spec: ContractSpec) -> list[str]:
    """First ``n`` contracts of ``spec`` not yet expired on ``base_date``, ordered by expiry.

    A contract is live while ``base_date <= expiry``. The scan starts one year before ``base_date`` so rules whose
    expiry falls in an earlier month (``month_offset < 0``) are covered.

    Args:
        base_date: Curve date.
        n: Number of contracts to return.
        spec: The product.

    Returns:
        Contract codes, nearest expiry first.
    """
    out: list[str] = []
    year = base_date.year - 1
    while len(out) < n:
        for month in spec.months:
            if spec.expiry(year, month) >= base_date:
                out.append(spec.code(year, month))
                if len(out) == n:
                    break
        year += 1
    return out
