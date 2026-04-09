"""
Smart Sorting Framework
========================
Dynamically selects the most optimal sorting algorithm based on
input data characteristics.

Classes:
    SortingAlgorithms  – six classic sorting algorithms
    Analyzer           – extracts features from the input data
    StrategySelector   – maps features to the best algorithm
    SmartSorter        – orchestrates the full workflow
"""

from __future__ import annotations

import logging
import math
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

# Force UTF-8 output on Windows consoles
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ──────────────────────────────────────────────
# Logging configuration
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SmartSorter")


# ═══════════════════════════════════════════════
#  1. Sorting Algorithms
# ═══════════════════════════════════════════════
class SortingAlgorithms:
    """Static implementations of six classic sorting algorithms.

    Every method receives a *copy* of the list and returns a new sorted list,
    leaving the original unchanged.
    """

    # ── Bubble Sort ───────────────────────────
    @staticmethod
    def bubble_sort(arr: List[int]) -> List[int]:
        """Bubble Sort.

        Time complexity:
            Best  : O(n)      – already sorted (with early-exit optimisation)
            Avg   : O(n²)
            Worst : O(n²)
        Space complexity: O(1) auxiliary
        Stable: Yes
        """
        a = arr[:]
        n = len(a)
        for i in range(n):
            swapped = False
            for j in range(n - 1 - i):
                if a[j] > a[j + 1]:
                    a[j], a[j + 1] = a[j + 1], a[j]
                    swapped = True
            if not swapped:
                break
        return a

    # ── Selection Sort ────────────────────────
    @staticmethod
    def selection_sort(arr: List[int]) -> List[int]:
        """Selection Sort.

        Time complexity:
            Best / Avg / Worst : O(n²)
        Space complexity: O(1) auxiliary
        Stable: No (standard implementation)
        """
        a = arr[:]
        n = len(a)
        for i in range(n):
            min_idx = i
            for j in range(i + 1, n):
                if a[j] < a[min_idx]:
                    min_idx = j
            a[i], a[min_idx] = a[min_idx], a[i]
        return a

    # ── Insertion Sort ────────────────────────
    @staticmethod
    def insertion_sort(arr: List[int]) -> List[int]:
        """Insertion Sort.

        Time complexity:
            Best  : O(n)     – already sorted
            Avg   : O(n²)
            Worst : O(n²)    – reverse sorted
        Space complexity: O(1) auxiliary
        Stable: Yes
        """
        a = arr[:]
        for i in range(1, len(a)):
            key = a[i]
            j = i - 1
            while j >= 0 and a[j] > key:
                a[j + 1] = a[j]
                j -= 1
            a[j + 1] = key
        return a

    # ── Merge Sort ────────────────────────────
    @staticmethod
    def merge_sort(arr: List[int]) -> List[int]:
        """Merge Sort.

        Time complexity:
            Best / Avg / Worst : O(n log n)
        Space complexity: O(n) auxiliary
        Stable: Yes
        """
        if len(arr) <= 1:
            return arr[:]

        def _merge_sort(a: List[int]) -> List[int]:
            if len(a) <= 1:
                return a
            mid = len(a) // 2
            left = _merge_sort(a[:mid])
            right = _merge_sort(a[mid:])
            return _merge(left, right)

        def _merge(left: List[int], right: List[int]) -> List[int]:
            merged: List[int] = []
            i = j = 0
            while i < len(left) and j < len(right):
                if left[i] <= right[j]:
                    merged.append(left[i])
                    i += 1
                else:
                    merged.append(right[j])
                    j += 1
            merged.extend(left[i:])
            merged.extend(right[j:])
            return merged

        return _merge_sort(arr[:])

    # ── Heap Sort ─────────────────────────────
    @staticmethod
    def heap_sort(arr: List[int]) -> List[int]:
        """Heap Sort.

        Time complexity:
            Best / Avg / Worst : O(n log n)
        Space complexity: O(1) auxiliary
        Stable: No
        """
        a = arr[:]
        n = len(a)

        def _sift_down(a: List[int], n: int, i: int) -> None:
            largest = i
            left = 2 * i + 1
            right = 2 * i + 2
            if left < n and a[left] > a[largest]:
                largest = left
            if right < n and a[right] > a[largest]:
                largest = right
            if largest != i:
                a[i], a[largest] = a[largest], a[i]
                _sift_down(a, n, largest)

        # Build max-heap
        for i in range(n // 2 - 1, -1, -1):
            _sift_down(a, n, i)

        # Extract elements
        for i in range(n - 1, 0, -1):
            a[0], a[i] = a[i], a[0]
            _sift_down(a, i, 0)

        return a

    # ── Quick Sort ────────────────────────────
    @staticmethod
    def quick_sort(arr: List[int]) -> List[int]:
        """Quick Sort (randomised pivot + 3-way partitioning for duplicates).

        Time complexity:
            Best  : O(n log n)
            Avg   : O(n log n)
            Worst : O(n²)   – rare with randomised pivot
        Space complexity: O(log n) auxiliary (call stack)
        Stable: No
        """
        a = arr[:]

        def _quick_sort(a: List[int], lo: int, hi: int) -> None:
            if lo >= hi:
                return
            # 3-way partition (Dutch National Flag)
            pivot = a[random.randint(lo, hi)]
            lt, gt, i = lo, hi, lo
            while i <= gt:
                if a[i] < pivot:
                    a[lt], a[i] = a[i], a[lt]
                    lt += 1
                    i += 1
                elif a[i] > pivot:
                    a[i], a[gt] = a[gt], a[i]
                    gt -= 1
                else:
                    i += 1
            _quick_sort(a, lo, lt - 1)
            _quick_sort(a, gt + 1, hi)

        if len(a) > 1:
            _quick_sort(a, 0, len(a) - 1)
        return a

    # ── Registry ──────────────────────────────
    @classmethod
    def get_algorithm(cls, name: str) -> Callable[[List[int]], List[int]]:
        """Look up an algorithm function by its canonical name."""
        registry = {
            "Bubble Sort": cls.bubble_sort,
            "Selection Sort": cls.selection_sort,
            "Insertion Sort": cls.insertion_sort,
            "Merge Sort": cls.merge_sort,
            "Heap Sort": cls.heap_sort,
            "Quick Sort": cls.quick_sort,
        }
        if name not in registry:
            raise ValueError(
                f"Unknown algorithm '{name}'. "
                f"Choose from: {', '.join(registry)}"
            )
        return registry[name]

    @classmethod
    def available_algorithms(cls) -> List[str]:
        """Return the list of algorithm names."""
        return [
            "Bubble Sort",
            "Selection Sort",
            "Insertion Sort",
            "Merge Sort",
            "Heap Sort",
            "Quick Sort",
        ]


# ═══════════════════════════════════════════════
#  2. Analyzer – extract features from input data
# ═══════════════════════════════════════════════
@dataclass
class DataProfile:
    """Container for all extracted data characteristics."""

    size: int
    size_label: str                # "tiny", "small", "medium", "large"
    sortedness: float              # 0.0 (random) … 1.0 (sorted)
    is_nearly_sorted: bool
    is_reverse_sorted: bool
    duplicate_ratio: float         # 0.0 (all unique) … 1.0 (all same)
    has_many_duplicates: bool
    skewness: float                # measure of distribution asymmetry
    is_skewed: bool
    memory_constrained: bool


class Analyzer:
    """Inspects an input list and produces a ``DataProfile``."""

    # Thresholds (class-level so they can be tuned)
    NEARLY_SORTED_THRESHOLD = 0.85
    REVERSE_SORTED_THRESHOLD = 0.85
    HIGH_DUPLICATE_THRESHOLD = 0.50
    SKEW_THRESHOLD = 1.0          # |skewness| above this → "skewed"

    SIZE_SMALL = 20
    SIZE_MEDIUM = 1_000
    SIZE_LARGE = 10_000

    def __init__(self, memory_constrained: bool = False) -> None:
        self.memory_constrained = memory_constrained

    # ── Public API ────────────────────────────
    def analyse(self, arr: List[int]) -> DataProfile:
        """Analyse *arr* and return a ``DataProfile``."""
        n = len(arr)
        size_label = self._classify_size(n)
        sortedness = self._sortedness(arr)
        reverse_sortedness = self._sortedness(arr[::-1])
        dup_ratio = self._duplicate_ratio(arr)
        skew = self._skewness(arr)

        profile = DataProfile(
            size=n,
            size_label=size_label,
            sortedness=sortedness,
            is_nearly_sorted=sortedness >= self.NEARLY_SORTED_THRESHOLD,
            is_reverse_sorted=reverse_sortedness >= self.REVERSE_SORTED_THRESHOLD,
            duplicate_ratio=dup_ratio,
            has_many_duplicates=dup_ratio >= self.HIGH_DUPLICATE_THRESHOLD,
            skewness=skew,
            is_skewed=abs(skew) >= self.SKEW_THRESHOLD,
            memory_constrained=self.memory_constrained,
        )
        logger.debug("DataProfile: %s", profile)
        return profile

    # ── Helpers ───────────────────────────────
    @staticmethod
    def _classify_size(n: int) -> str:
        if n <= Analyzer.SIZE_SMALL:
            return "tiny"
        if n <= Analyzer.SIZE_MEDIUM:
            return "small"
        if n <= Analyzer.SIZE_LARGE:
            return "medium"
        return "large"

    @staticmethod
    def _sortedness(arr: List[int]) -> float:
        """Fraction of adjacent pairs that are in non-decreasing order."""
        if len(arr) <= 1:
            return 1.0
        ordered = sum(1 for i in range(len(arr) - 1) if arr[i] <= arr[i + 1])
        return ordered / (len(arr) - 1)

    @staticmethod
    def _duplicate_ratio(arr: List[int]) -> float:
        """Fraction of elements that are duplicates."""
        if not arr:
            return 0.0
        unique = len(set(arr))
        return 1.0 - unique / len(arr)

    @staticmethod
    def _skewness(arr: List[int]) -> float:
        """Pearson's moment coefficient of skewness."""
        n = len(arr)
        if n < 3:
            return 0.0
        mean = sum(arr) / n
        m2 = sum((x - mean) ** 2 for x in arr) / n
        m3 = sum((x - mean) ** 3 for x in arr) / n
        if m2 == 0:
            return 0.0
        return m3 / (m2 ** 1.5)


# ═══════════════════════════════════════════════
#  3. Strategy Selector – decision engine
# ═══════════════════════════════════════════════
@dataclass
class Decision:
    """Holds the selected algorithm and the reason for the selection."""

    algorithm: str
    reason: str
    details: List[str] = field(default_factory=list)


class StrategySelector:
    """Rule-based decision engine.

    Priority-ordered rules are evaluated top to bottom; the first matching
    rule determines the algorithm.
    """

    def select(self, profile: DataProfile) -> Decision:
        details: List[str] = []

        # Rule 1 – tiny dataset
        if profile.size_label == "tiny":
            reason = (
                "Insertion Sort is optimal for tiny datasets (n ≤ 20) due to "
                "minimal overhead and excellent cache performance."
            )
            details.append(f"Size={profile.size} → classified as 'tiny'")
            logger.info("Rule 1 matched: tiny dataset → Insertion Sort")
            return Decision("Insertion Sort", reason, details)

        # Rule 2 – nearly sorted
        if profile.is_nearly_sorted:
            reason = (
                "Insertion Sort runs in near-O(n) time on nearly-sorted data "
                f"(sortedness={profile.sortedness:.2f})."
            )
            details.append(f"Sortedness={profile.sortedness:.2f} ≥ {Analyzer.NEARLY_SORTED_THRESHOLD}")
            logger.info("Rule 2 matched: nearly sorted → Insertion Sort")
            return Decision("Insertion Sort", reason, details)

        # Rule 3 – memory constrained
        if profile.memory_constrained:
            reason = (
                "Heap Sort guarantees O(n log n) with O(1) auxiliary space, "
                "ideal under memory constraints."
            )
            details.append("Memory-constrained flag is set")
            logger.info("Rule 3 matched: memory constrained → Heap Sort")
            return Decision("Heap Sort", reason, details)

        # Rule 4 – many duplicates
        if profile.has_many_duplicates:
            reason = (
                "Quick Sort with 3-way partitioning efficiently handles data "
                f"with high duplicate ratio ({profile.duplicate_ratio:.2f})."
            )
            details.append(f"Duplicate ratio={profile.duplicate_ratio:.2f} ≥ {Analyzer.HIGH_DUPLICATE_THRESHOLD}")
            logger.info("Rule 4 matched: many duplicates → Quick Sort")
            return Decision("Quick Sort", reason, details)

        # Rule 5 – large & skewed distribution
        if profile.size_label in ("medium", "large") and profile.is_skewed:
            reason = (
                "Merge Sort provides stable O(n log n) worst-case performance, "
                f"critical for large skewed distributions (skew={profile.skewness:.2f})."
            )
            details.append(f"Size='{profile.size_label}' and |skew|={abs(profile.skewness):.2f} ≥ {Analyzer.SKEW_THRESHOLD}")
            logger.info("Rule 5 matched: large + skewed → Merge Sort")
            return Decision("Merge Sort", reason, details)

        # Rule 6 – large dataset, general case
        if profile.size_label in ("medium", "large"):
            reason = (
                "Quick Sort delivers the fastest average-case O(n log n) "
                "performance for large datasets."
            )
            details.append(f"Size='{profile.size_label}', no special conditions triggered")
            logger.info("Rule 6 matched: large general-purpose → Quick Sort")
            return Decision("Quick Sort", reason, details)

        # Rule 7 – fallback for small datasets
        reason = (
            "Insertion Sort is a safe, efficient default for small-to-medium "
            "datasets with no special characteristics."
        )
        details.append("No higher-priority rule matched; defaulting to Insertion Sort")
        logger.info("Rule 7 (fallback): default → Insertion Sort")
        return Decision("Insertion Sort", reason, details)


# ═══════════════════════════════════════════════
#  4. SmartSorter – orchestrator
# ═══════════════════════════════════════════════
@dataclass
class SortResult:
    """Full result returned by ``SmartSorter.sort``."""

    input_array: List[int]
    sorted_array: List[int]
    algorithm: str
    reason: str
    decision_details: List[str]
    elapsed_seconds: float
    profile: DataProfile


class SmartSorter:
    """Orchestrates: analyse → select → sort → report.

    Parameters
    ----------
    memory_constrained : bool
        Forwarded to ``Analyzer`` to signal limited memory.
    override_algorithm : str | None
        If provided, skip the decision engine and use this algorithm directly.
    """

    def __init__(
        self,
        memory_constrained: bool = False,
        override_algorithm: Optional[str] = None,
    ) -> None:
        self.analyzer = Analyzer(memory_constrained=memory_constrained)
        self.selector = StrategySelector()
        self.override_algorithm = override_algorithm

    def sort(self, arr: List[int]) -> SortResult:
        """Main entry point: analyse, decide, sort, return ``SortResult``."""
        logger.info("─── SmartSorter.sort() called with %d elements ───", len(arr))

        # Step 1: Analyse
        profile = self.analyzer.analyse(arr)

        # Step 2: Select algorithm
        if self.override_algorithm:
            decision = Decision(
                algorithm=self.override_algorithm,
                reason=f"User override: '{self.override_algorithm}' selected manually.",
                details=["Manual override — decision engine bypassed"],
            )
            logger.info("User override → %s", self.override_algorithm)
        else:
            decision = self.selector.select(profile)

        # Step 3: Execute
        algo_fn = SortingAlgorithms.get_algorithm(decision.algorithm)
        start = time.perf_counter()
        sorted_arr = algo_fn(arr)
        elapsed = time.perf_counter() - start
        logger.info(
            "Sorted %d elements with %s in %.6f s",
            len(arr), decision.algorithm, elapsed,
        )

        return SortResult(
            input_array=arr,
            sorted_array=sorted_arr,
            algorithm=decision.algorithm,
            reason=decision.reason,
            decision_details=decision.details,
            elapsed_seconds=elapsed,
            profile=profile,
        )

    # ── Pretty-print helper ───────────────────
    @staticmethod
    def format_report(result: SortResult, show_arrays: bool = True) -> str:
        """Return a human-readable report string."""
        p = result.profile
        lines = [
            "╔══════════════════════════════════════════════════╗",
            "║           SMART SORTING FRAMEWORK REPORT        ║",
            "╚══════════════════════════════════════════════════╝",
        ]
        if show_arrays:
            preview = str(result.input_array)
            if len(preview) > 80:
                preview = preview[:77] + "..."
            lines.append(f"\n  Input : {preview}")
        lines.append(f"\n  ── Analysis ──────────────────────────────────")
        lines.append(f"  Size            : {p.size} ({p.size_label})")
        lines.append(f"  Sortedness      : {p.sortedness:.2%}")
        lines.append(f"  Nearly sorted   : {'Yes' if p.is_nearly_sorted else 'No'}")
        lines.append(f"  Reverse sorted  : {'Yes' if p.is_reverse_sorted else 'No'}")
        lines.append(f"  Duplicate ratio : {p.duplicate_ratio:.2%}")
        lines.append(f"  Distribution    : skew = {p.skewness:+.3f}"
                      f" ({'skewed' if p.is_skewed else 'uniform'})")
        lines.append(f"  Memory limited  : {'Yes' if p.memory_constrained else 'No'}")

        lines.append(f"\n  ── Decision ──────────────────────────────────")
        lines.append(f"  Algorithm       : {result.algorithm}")
        lines.append(f"  Reason          : {result.reason}")
        for d in result.decision_details:
            lines.append(f"                    ‣ {d}")

        lines.append(f"\n  ── Result ────────────────────────────────────")
        lines.append(f"  Time            : {result.elapsed_seconds:.6f} s")
        if show_arrays:
            preview = str(result.sorted_array)
            if len(preview) > 80:
                preview = preview[:77] + "..."
            lines.append(f"  Sorted output   : {preview}")
        lines.append("")
        return "\n".join(lines)


# ═══════════════════════════════════════════════
#  5. Standalone execution
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    demo_data = [10, 9, 8, 7, 6]
    sorter = SmartSorter()
    result = sorter.sort(demo_data)
    print(SmartSorter.format_report(result))
