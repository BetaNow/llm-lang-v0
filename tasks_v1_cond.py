"""v1 tasks, category 'cond'. Same format as tasks.py: T(name, cat, desc, header, py, body, examples, gen, spec)."""
TASKS = []
L = lambda lo=0, hi=8, a=-20, b=20, s=False: ("list", lo, hi, a, b, s)


def T(name, cat, desc, header, py, body, examples, gen=None, spec=None):
    assert spec in ("strong", "weak"), name
    TASKS.append(dict(name=name, cat=cat, desc=desc, header=header.strip("\n"), py=py.strip("\n"),
                      veri=header.strip("\n") + "\n" + body.strip("\n"), examples=examples, gen=gen or {},
                      spec=spec))


# ---------------------------------------------------------------------------
# Strong specifications: the contracts characterise the result completely.
# ---------------------------------------------------------------------------

T("fiscal_quarter", "cond", "A fiscal year starts in month start (1 = January ... 12 = December). Return the fiscal quarter (1, 2, 3 or 4) of month m: the months start, start + 1, start + 2 form quarter 1, the next three months form quarter 2, and so on, wrapping from December (12) to January (1).", """
def fiscal_quarter(m: int, start: int) -> int:
    requires 1 <= m <= 12 and 1 <= start <= 12
    ensures 1 <= result <= 4
    ensures 3 * result - 3 <= (m - start + 12) % 12 < 3 * result
""", """
def fiscal_quarter(m: int, start: int) -> int:
    return (m - start) % 12 // 3 + 1
""", """
    let off: int = m - start
    if off < 0:
        off = off + 12
    if off < 3:
        return 1
    if off < 6:
        return 2
    if off < 9:
        return 3
    return 4
""", [(5, 4), (2, 10), (9, 10)], {"m": ("int", 1, 12), "start": ("int", 1, 12)}, "strong")

T("compare_versions", "cond", "Compare the version major1.minor1 with the version major2.minor2: return -1 if the first version is older, 0 if both are the same, 1 if the first version is newer. Major numbers are compared first; minor numbers only break ties between equal major numbers.", """
def compare_versions(major1: int, minor1: int, major2: int, minor2: int) -> int:
    requires major1 >= 0 and major2 >= 0 and 0 <= minor1 < 1000 and 0 <= minor2 < 1000
    ensures -1 <= result <= 1
    ensures (result == 0) == (major1 * 1000 + minor1 == major2 * 1000 + minor2)
    ensures (result == 1) == (major1 * 1000 + minor1 > major2 * 1000 + minor2)
""", """
def compare_versions(major1, minor1, major2, minor2):
    first, second = (major1, minor1), (major2, minor2)
    return (first > second) - (first < second)
""", """
    if major1 != major2:
        if major1 > major2:
            return 1
        return -1
    if minor1 > minor2:
        return 1
    if minor1 < minor2:
        return -1
    return 0
""", [(2, 1, 1, 9), (1, 4, 1, 10), (3, 3, 3, 3)],
  {"major1": ("int", 0, 3), "minor1": ("int", 0, 12), "major2": ("int", 0, 3), "minor2": ("int", 0, 12)}, "strong")

T("rps_winner", "cond", "Rock-paper-scissors. Moves are coded 0 = rock, 1 = paper, 2 = scissors; rock beats scissors, paper beats rock, scissors beats paper. Player A plays a and player B plays b. Return 0 for a draw, 1 if A wins, 2 if B wins.", """
def rps_winner(a: int, b: int) -> int:
    requires 0 <= a <= 2 and 0 <= b <= 2
    ensures result == (a - b + 3) % 3
""", """
def rps_winner(a, b):
    if a == b:
        return 0
    beats = {0: 2, 1: 0, 2: 1}
    return 1 if beats[a] == b else 2
""", """
    if a == b:
        return 0
    if (a == 0 and b == 2) or (a == 1 and b == 0) or (a == 2 and b == 1):
        return 1
    return 2
""", [(0, 2), (0, 1), (2, 2)], {"a": ("int", 0, 2), "b": ("int", 0, 2)}, "strong")

T("intervals_overlap", "cond", "Return True if the closed intervals [a1, a2] and [b1, b2] have at least one point in common (intervals that only touch at an end point, like [1, 5] and [5, 9], do overlap).", """
def intervals_overlap(a1: int, a2: int, b1: int, b2: int) -> bool:
    requires a1 <= a2 and b1 <= b2
    ensures result == (max(a1, b1) <= min(a2, b2))
""", """
def intervals_overlap(a1, a2, b1, b2):
    return not (a2 < b1 or b2 < a1)
""", """
    if a2 < b1:
        return False
    if b2 < a1:
        return False
    return True
""", [(1, 5, 5, 9), (1, 4, 6, 9), (3, 8, 4, 5)],
  {"a1": ("int", -10, 10), "a2": ("int", -10, 10), "b1": ("int", -10, 10), "b2": ("int", -10, 10)}, "strong")

T("overlap_length", "cond", "The half-open interval [a1, a2) contains the integers x with a1 <= x < a2 (and [b1, b2) likewise). Return how many integers belong to both intervals (0 if they do not overlap).", """
def overlap_length(a1: int, a2: int, b1: int, b2: int) -> int:
    requires a1 <= a2 and b1 <= b2
    ensures result == max(0, min(a2, b2) - max(a1, b1))
""", """
def overlap_length(a1, a2, b1, b2):
    common = set(range(a1, a2)) & set(range(b1, b2))
    return len(common)
""", """
    let lo: int = a1
    if b1 > lo:
        lo = b1
    let hi: int = a2
    if b2 < hi:
        hi = b2
    if hi <= lo:
        return 0
    return hi - lo
""", [(0, 10, 5, 20), (0, 3, 3, 8), (2, 4, 0, 9)],
  {"a1": ("int", -10, 10), "a2": ("int", -10, 10), "b1": ("int", -10, 10), "b2": ("int", -10, 10)}, "strong")

T("point_position", "cond", "Locate x relative to the interval from lo to hi (lo < hi): return 0 if x is strictly inside (lo < x < hi), 1 if x is on the boundary (x == lo or x == hi), 2 if x is outside (x < lo or x > hi).", """
def point_position(x: int, lo: int, hi: int) -> int:
    requires lo < hi
    ensures 0 <= result <= 2
    ensures (result == 0) == (lo < x and x < hi)
    ensures (result == 1) == (x == lo or x == hi)
""", """
def point_position(x, lo, hi):
    if x in (lo, hi):
        return 1
    return 0 if lo < x < hi else 2
""", """
    if x < lo or x > hi:
        return 2
    if x == lo or x == hi:
        return 1
    return 0
""", [(5, 0, 10), (10, 0, 10), (-3, 0, 10)], {"x": ("int", -3, 12), "lo": ("int", 0, 5), "hi": ("int", 3, 9)}, "strong")

T("minutes_between", "cond", "Times are given on a 24-hour clock as hours (0 to 23) and minutes (0 to 59). Return the number of minutes from the time h1:m1 forward to the next occurrence of the time h2:m2, possibly passing midnight; 0 if both times are equal. The result is between 0 and 1439.", """
def minutes_between(h1: int, m1: int, h2: int, m2: int) -> int:
    requires 0 <= h1 < 24 and 0 <= h2 < 24 and 0 <= m1 < 60 and 0 <= m2 < 60
    ensures 0 <= result < 1440
    ensures (h1 * 60 + m1 + result) % 1440 == h2 * 60 + m2
""", """
def minutes_between(h1, m1, h2, m2):
    return ((h2 * 60 + m2) - (h1 * 60 + m1)) % (24 * 60)
""", """
    let t1: int = h1 * 60 + m1
    let t2: int = h2 * 60 + m2
    if t2 >= t1:
        return t2 - t1
    return t2 + 1440 - t1
""", [(23, 30, 0, 15), (8, 0, 17, 30), (12, 0, 12, 0)],
  {"h1": ("int", 0, 23), "m1": ("int", 0, 59), "h2": ("int", 0, 23), "m2": ("int", 0, 59)}, "strong")

T("closest_to_target", "cond", "Return whichever of a and b is closer to t (smaller absolute difference). If both are equally close, return the smaller of a and b.", """
def closest_to_target(a: int, b: int, t: int) -> int:
    ensures result == a or result == b
    ensures abs(result - t) <= abs(a - t) and abs(result - t) <= abs(b - t)
    ensures abs(a - t) != abs(b - t) or result == min(a, b)
""", """
def closest_to_target(a, b, t):
    return min(a, b, key=lambda v: (abs(v - t), v))
""", """
    let da: int = abs(a - t)
    let db: int = abs(b - t)
    if da < db:
        return a
    if db < da:
        return b
    return min(a, b)
""", [(3, 7, 5), (10, -2, 1), (4, 9, 8)], {"a": ("int", -10, 10), "b": ("int", -10, 10), "t": ("int", -10, 10)}, "strong")

T("exactly_one", "cond", "Return True if exactly one of the three booleans a, b, c is True.", """
def exactly_one(a: bool, b: bool, c: bool) -> bool:
    ensures result == ((1 if a else 0) + (1 if b else 0) + (1 if c else 0) == 1)
""", """
def exactly_one(a, b, c):
    return [a, b, c].count(True) == 1
""", """
    if a:
        return not b and not c
    if b:
        return not c
    return c
""", [(True, False, False), (True, True, False), (False, False, False)], {}, "strong")

T("king_move", "cond", "On an 8x8 chessboard with columns and rows numbered 1 to 8, return True if a king on square (x1, y1) can move to square (x2, y2) in one move: the target is a different square at most one step away horizontally, vertically or diagonally.", """
def king_move(x1: int, y1: int, x2: int, y2: int) -> bool:
    requires 1 <= x1 <= 8 and 1 <= y1 <= 8 and 1 <= x2 <= 8 and 1 <= y2 <= 8
    ensures result == (max(abs(x1 - x2), abs(y1 - y2)) == 1)
""", """
def king_move(x1, y1, x2, y2):
    dx, dy = abs(x1 - x2), abs(y1 - y2)
    return (dx, dy) != (0, 0) and dx <= 1 and dy <= 1
""", """
    let dx: int = x1 - x2
    if dx < 0:
        dx = -dx
    let dy: int = y1 - y2
    if dy < 0:
        dy = -dy
    if dx == 0 and dy == 0:
        return False
    return dx <= 1 and dy <= 1
""", [(4, 4, 5, 5), (4, 4, 4, 4), (2, 3, 4, 3)],
  {"x1": ("int", 3, 6), "y1": ("int", 3, 6), "x2": ("int", 3, 6), "y2": ("int", 3, 6)}, "strong")

T("knight_move", "cond", "On an 8x8 chessboard with columns and rows numbered 1 to 8, return True if a knight on square (x1, y1) can move to square (x2, y2) in one move: two squares in one direction and one square in the perpendicular direction.", """
def knight_move(x1: int, y1: int, x2: int, y2: int) -> bool:
    requires 1 <= x1 <= 8 and 1 <= y1 <= 8 and 1 <= x2 <= 8 and 1 <= y2 <= 8
    ensures result == (abs(x1 - x2) * abs(y1 - y2) == 2)
""", """
def knight_move(x1, y1, x2, y2):
    return {abs(x1 - x2), abs(y1 - y2)} == {1, 2}
""", """
    let dx: int = abs(x1 - x2)
    let dy: int = abs(y1 - y2)
    return (dx == 1 and dy == 2) or (dx == 2 and dy == 1)
""", [(1, 1, 2, 3), (4, 4, 6, 6), (5, 2, 3, 1)],
  {"x1": ("int", 2, 6), "y1": ("int", 2, 6), "x2": ("int", 2, 6), "y2": ("int", 2, 6)}, "strong")

T("thermostat", "cond", "A heating controller with hysteresis. Given the room temperature temp, the target temperature and the current heating state (heating), return the new heating state: True if temp < target - 2, False if temp > target + 2, and otherwise (target - 2 <= temp <= target + 2) the unchanged current state.", """
def thermostat(temp: int, target: int, heating: bool) -> bool:
    ensures temp >= target - 2 or result
    ensures temp <= target + 2 or not result
    ensures temp < target - 2 or temp > target + 2 or result == heating
""", """
def thermostat(temp, target, heating):
    if temp < target - 2:
        return True
    if temp > target + 2:
        return False
    return heating
""", """
    let low: int = target - 2
    let high: int = target + 2
    if heating:
        return temp <= high
    return temp < low
""", [(15, 20, False), (21, 20, False), (23, 20, True)], {"temp": ("int", 12, 28), "target": ("int", 18, 22)}, "strong")

T("blackjack_best", "cond", "Two card-hand totals a and b (both at least 1) are compared in blackjack: return the total that is closest to 21 without exceeding it. If both totals exceed 21, return 0.", """
def blackjack_best(a: int, b: int) -> int:
    requires a >= 1 and b >= 1
    ensures result == 0 or result == a or result == b
    ensures result <= 21
    ensures (a > 21 or result >= a) and (b > 21 or result >= b)
""", """
def blackjack_best(a, b):
    return max((v for v in (a, b) if v <= 21), default=0)
""", """
    if a > 21 and b > 21:
        return 0
    if a > 21:
        return b
    if b > 21:
        return a
    return max(a, b)
""", [(19, 21), (22, 18), (25, 30)], {"a": ("int", 10, 30), "b": ("int", 10, 30)}, "strong")

T("to_24h", "cond", "Convert an hour h on a 12-hour clock (1 to 12) with pm = False for AM and pm = True for PM into an hour on a 24-hour clock (0 to 23). 12 AM is midnight (0) and 12 PM is noon (12).", """
def to_24h(h: int, pm: bool) -> int:
    requires 1 <= h <= 12
    ensures 0 <= result <= 23
    ensures result % 12 == h % 12
    ensures (result >= 12) == pm
""", """
def to_24h(h, pm):
    return h % 12 + (12 if pm else 0)
""", """
    if h == 12:
        if pm:
            return 12
        return 0
    if pm:
        return h + 12
    return h
""", [(12, False), (3, True), (12, True)], {"h": ("int", 1, 12)}, "strong")

T("sum_two_largest", "cond", "Return the sum of the two largest of the three integers a, b, c (if several are equal, any two of the largest values count, e.g. 4, 4, 4 gives 8).", """
def sum_two_largest(a: int, b: int, c: int) -> int:
    ensures result == a + b + c - min(a, b, c)
""", """
def sum_two_largest(a, b, c):
    return sum(sorted([a, b, c])[1:])
""", """
    if a <= b and a <= c:
        return b + c
    if b <= a and b <= c:
        return a + c
    return a + b
""", [(5, 1, 3), (-2, -7, -1), (4, 4, 4)], {"a": ("int", -10, 10), "b": ("int", -10, 10), "c": ("int", -10, 10)}, "strong")

T("grid_neighbors", "cond", "A grid has rows rows and cols columns; cells are indexed from 0, so 0 <= r < rows and 0 <= c < cols. Return how many of the (up to 8) cells surrounding cell (r, c), diagonals included, lie inside the grid. For example a corner cell of a 3x3 grid has 3 neighbours.", """
def grid_neighbors(r: int, c: int, rows: int, cols: int) -> int:
    requires rows >= 1 and cols >= 1 and 0 <= r < rows and 0 <= c < cols
    ensures result == (min(r + 1, rows - 1) - max(r - 1, 0) + 1) * (min(c + 1, cols - 1) - max(c - 1, 0) + 1) - 1
""", """
def grid_neighbors(r, c, rows, cols):
    return sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
               if (dr, dc) != (0, 0) and 0 <= r + dr < rows and 0 <= c + dc < cols)
""", """
    let nr: int = 1
    if r > 0:
        nr += 1
    if r < rows - 1:
        nr += 1
    let nc: int = 1
    if c > 0:
        nc += 1
    if c < cols - 1:
        nc += 1
    return nr * nc - 1
""", [(0, 0, 3, 3), (1, 1, 3, 4), (0, 2, 1, 5)],
  {"r": ("int", 0, 3), "c": ("int", 0, 3), "rows": ("int", 1, 4), "cols": ("int", 1, 4)}, "strong")


# ---------------------------------------------------------------------------
# Weak specifications: the contracts hold but leave wrong results through.
# ---------------------------------------------------------------------------

T("season", "cond", "Return the season of month m (1 = January ... 12 = December) as a code: 0 = winter, 1 = spring, 2 = summer, 3 = autumn. In the northern hemisphere (south = False) winter is December, January, February; spring is March to May; summer is June to August; autumn is September to November. In the southern hemisphere (south = True) the seasons are swapped: winter is June to August, spring is September to November, summer is December to February, autumn is March to May.", """
def season(m: int, south: bool) -> int:
    requires 1 <= m <= 12
    ensures 0 <= result <= 3
""", """
def season(m, south):
    north = (m % 12) // 3
    return (north + 2) % 4 if south else north
""", """
    let s: int = 3
    if m == 12 or m <= 2:
        s = 0
    elif m <= 5:
        s = 1
    elif m <= 8:
        s = 2
    if south:
        if s >= 2:
            s = s - 2
        else:
            s = s + 2
    return s
""", [(1, False), (1, True), (10, True)], {"m": ("int", 1, 12)}, "weak")

T("bmi_category", "cond", "The body mass index is BMI = weight / (height / 100)^2, with weight in kg and height in cm, computed exactly (no rounding). Return 0 (underweight) if BMI < 18.5, 1 (normal) if 18.5 <= BMI < 25, 2 (overweight) if 25 <= BMI < 30, 3 (obese) if BMI >= 30.", """
def bmi_category(weight: int, height: int) -> int:
    requires 20 <= weight <= 300 and 100 <= height <= 250
    ensures 0 <= result <= 3
""", """
def bmi_category(weight, height):
    bmi = weight * 10000 / height ** 2
    for code, upper in enumerate((18.5, 25, 30)):
        if bmi < upper:
            return code
    return 3
""", """
    let w: int = weight * 10000
    let h2: int = height * height
    if 2 * w < 37 * h2:
        return 0
    if w < 25 * h2:
        return 1
    if w < 30 * h2:
        return 2
    return 3
""", [(50, 180), (81, 180), (100, 170)], {"weight": ("int", 45, 105), "height": ("int", 155, 200)}, "weak")

T("day_of_year", "cond", "Return the day number within the year (1 to 366) of the valid date day d of month m (1 = January ... 12 = December); leap tells whether the year is a leap year (February then has 29 days instead of 28).", """
def day_of_year(d: int, m: int, leap: bool) -> int:
    requires 1 <= m <= 12 and 1 <= d <= 31
    requires d <= 30 or m in [1, 3, 5, 7, 8, 10, 12]
    requires m != 2 or d <= 28 or (leap and d == 29)
    ensures 1 <= result <= 366
    ensures m != 1 or result == d
""", """
def day_of_year(d, m, leap):
    lengths = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return sum(lengths[:m - 1]) + d
""", """
    let before: list[int] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    let n: int = before[m - 1] + d
    if leap and m > 2:
        n = n + 1
    return n
""", [(1, 3, False), (1, 3, True), (31, 12, True)], {"d": ("int", 1, 31), "m": ("int", 1, 12)}, "weak")

T("valid_date", "cond", "Return True if day d of month m of year y is a valid date of the Gregorian calendar: months go from 1 to 12; April, June, September and November have 30 days; February has 29 days in a leap year and 28 otherwise; the other months have 31 days. A year is a leap year if it is divisible by 4, except years divisible by 100 that are not divisible by 400.", """
def valid_date(d: int, m: int, y: int) -> bool:
    requires y >= 1
    ensures not result or (1 <= m <= 12 and 1 <= d <= 31)
""", """
def valid_date(d, m, y):
    if not 1 <= m <= 12 or d < 1:
        return False
    leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    lengths = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return d <= lengths[m - 1]
""", """
    if m < 1 or m > 12 or d < 1:
        return False
    if m == 2:
        let leap: bool = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
        if leap:
            return d <= 29
        return d <= 28
    if m == 4 or m == 6 or m == 9 or m == 11:
        return d <= 30
    return d <= 31
""", [(29, 2, 1900), (29, 2, 2024), (31, 4, 2023)], {"d": ("int", 0, 32), "m": ("int", 0, 13), "y": ("int", 1896, 2004)}, "weak")

T("tennis_state", "cond", "p1 and p2 are the points won so far by players 1 and 2 in a tennis game. Return 1 if player 1 has won (p1 >= 4 and p1 - p2 >= 2), 2 if player 2 has won (p2 >= 4 and p2 - p1 >= 2). Otherwise, if both players have at least 3 points, return 3 for deuce (p1 == p2), 4 for advantage player 1 (p1 > p2), 5 for advantage player 2 (p2 > p1). In every other case return 0 (game in progress).", """
def tennis_state(p1: int, p2: int) -> int:
    requires 0 <= p1 <= 20 and 0 <= p2 <= 20
    ensures 0 <= result <= 5
    ensures result != 1 or p1 >= 4
""", """
def tennis_state(p1, p2):
    if p1 >= 4 and p1 - p2 >= 2:
        return 1
    if p2 >= 4 and p2 - p1 >= 2:
        return 2
    if min(p1, p2) >= 3:
        return 3 if p1 == p2 else (4 if p1 > p2 else 5)
    return 0
""", """
    if p1 >= 3 and p2 >= 3 and abs(p1 - p2) <= 1:
        if p1 == p2:
            return 3
        if p1 > p2:
            return 4
        return 5
    if p1 >= 4 and p1 >= p2 + 2:
        return 1
    if p2 >= 4 and p2 >= p1 + 2:
        return 2
    return 0
""", [(4, 2), (5, 4), (3, 1)], {"p1": ("int", 0, 7), "p2": ("int", 0, 7)}, "weak")

T("ordinal_suffix", "cond", "Return a code for the English ordinal suffix of n (n >= 0): 1 for 'st', 2 for 'nd', 3 for 'rd', 0 for 'th'. Numbers whose last two digits are 11, 12 or 13 take 'th'; otherwise a last digit of 1, 2 or 3 gives 'st', 'nd' or 'rd' respectively; all other numbers take 'th'.", """
def ordinal_suffix(n: int) -> int:
    requires n >= 0
    ensures 0 <= result <= 3
    ensures result == 0 or n % 10 == result
""", """
def ordinal_suffix(n):
    if 11 <= n % 100 <= 13:
        return 0
    return {1: 1, 2: 2, 3: 3}.get(n % 10, 0)
""", """
    let t: int = n % 100
    if t >= 11 and t <= 13:
        return 0
    let u: int = n % 10
    if u >= 1 and u <= 3:
        return u
    return 0
""", [(21,), (112,), (3,)], {"n": ("int", 0, 250)}, "weak")

T("speeding_fine", "cond", "A driver drove at speed (km/h) where the limit is limit. Let excess = speed - limit. The fine is 0 if excess <= 0, 50 if 1 <= excess <= 10, 150 if 11 <= excess <= 20, 300 if 21 <= excess <= 40, and 600 if excess > 40. In a school zone (school_zone = True) the fine is doubled. Return the fine.", """
def speeding_fine(speed: int, limit: int, school_zone: bool) -> int:
    requires 0 <= speed <= 300 and 10 <= limit <= 130
    ensures 0 <= result <= 1200
    ensures speed > limit or result == 0
""", """
def speeding_fine(speed, limit, school_zone):
    excess = speed - limit
    fine = 0
    for threshold, amount in ((0, 50), (10, 150), (20, 300), (40, 600)):
        if excess > threshold:
            fine = amount
    return 2 * fine if school_zone else fine
""", """
    let excess: int = speed - limit
    let fine: int = 0
    if excess > 40:
        fine = 600
    elif excess > 20:
        fine = 300
    elif excess > 10:
        fine = 150
    elif excess > 0:
        fine = 50
    if school_zone:
        fine = fine * 2
    return fine
""", [(65, 50, False), (55, 50, True), (120, 70, False)], {"speed": ("int", 40, 110), "limit": ("int", 50, 80)}, "weak")

T("discount_price", "cond", "Return the price to pay, in cents, for an order of total cents. Members (member = True) first get 10% off: subtract total // 10. Then, if coupon is True and the amount after the member discount is at least 3000, subtract a further 500.", """
def discount_price(total: int, member: bool, coupon: bool) -> int:
    requires total >= 0
    ensures 0 <= result <= total
""", """
def discount_price(total, member, coupon):
    price = total - total // 10 if member else total
    if coupon and price >= 3000:
        price -= 500
    return price
""", """
    let p: int = total
    if member:
        p = p - total // 10
    if coupon:
        if p >= 3000:
            p = p - 500
    return p
""", [(4000, True, True), (3200, True, True), (3000, False, True)], {"total": ("int", 0, 6000)}, "weak")

T("water_state", "cond", "Return the state of water at temperature temp (degrees Celsius) and altitude (metres): the boiling point is 100 - altitude // 300. Return 0 (solid) if temp <= 0, 2 (gas) if temp >= the boiling point, and 1 (liquid) otherwise.", """
def water_state(temp: int, altitude: int) -> int:
    requires 0 <= altitude <= 9000
    ensures 0 <= result <= 2
    ensures temp > 0 or result == 0
""", """
def water_state(temp, altitude):
    boiling = 100 - altitude // 300
    if temp <= 0:
        return 0
    return 2 if temp >= boiling else 1
""", """
    if temp <= 0:
        return 0
    let boil: int = 100 - altitude // 300
    if temp < boil:
        return 1
    return 2
""", [(95, 1800), (95, 0), (0, 0)], {"temp": ("int", -10, 105), "altitude": ("int", 0, 9000)}, "weak")

T("trick_winner", "cond", "Two cards are played in a trick of a card game: card 1 (rank r1, suit s1) is led, then card 2 (rank r2, suit s2) is played. Ranks go from 2 to 14, suits are coded 0 to 3, and trump is the trump suit. If both cards have the same suit, the higher rank wins. Otherwise card 2 wins if its suit is the trump suit, and card 1 wins in every other case. Return the winning card, 1 or 2.", """
def trick_winner(r1: int, s1: int, r2: int, s2: int, trump: int) -> int:
    requires 2 <= r1 <= 14 and 2 <= r2 <= 14 and 0 <= s1 <= 3 and 0 <= s2 <= 3 and 0 <= trump <= 3
    requires r1 != r2 or s1 != s2
    ensures result == 1 or result == 2
    ensures s1 == s2 or s2 == trump or result == 1
""", """
def trick_winner(r1, s1, r2, s2, trump):
    if s1 == s2:
        return 1 if r1 > r2 else 2
    return 2 if s2 == trump else 1
""", """
    if s2 == s1:
        if r2 > r1:
            return 2
        return 1
    if s2 == trump:
        return 2
    return 1
""", [(10, 0, 3, 2, 2), (5, 1, 14, 3, 0), (9, 2, 12, 2, 1)],
  {"r1": ("int", 2, 14), "s1": ("int", 0, 3), "r2": ("int", 2, 14), "s2": ("int", 0, 3), "trump": ("int", 0, 3)}, "weak")

T("distinct_count3", "cond", "Return how many distinct values there are among the three integers a, b, c (1, 2 or 3).", """
def distinct_count3(a: int, b: int, c: int) -> int:
""", """
def distinct_count3(a, b, c):
    return len({a, b, c})
""", """
    if a == b and b == c:
        return 1
    if a == b or b == c or a == c:
        return 2
    return 3
""", [(2, 7, 2), (1, 5, 9), (4, 4, 4)], {"a": ("int", -3, 3), "b": ("int", -3, 3), "c": ("int", -3, 3)}, "weak")

T("in_range_count", "cond", "Return how many of the three integers a, b, c lie in the closed interval [lo, hi] (both ends included).", """
def in_range_count(a: int, b: int, c: int, lo: int, hi: int) -> int:
    requires lo <= hi
    ensures 0 <= result <= 3
""", """
def in_range_count(a, b, c, lo, hi):
    return sum(lo <= v <= hi for v in (a, b, c))
""", """
    let n: int = 0
    if lo <= a and a <= hi:
        n += 1
    if lo <= b and b <= hi:
        n += 1
    if lo <= c and c <= hi:
        n += 1
    return n
""", [(1, 5, 10, 5, 10), (-3, 0, 3, 1, 2), (7, 7, 8, 7, 9)],
  {"a": ("int", -10, 10), "b": ("int", -10, 10), "c": ("int", -10, 10), "lo": ("int", -5, 5), "hi": ("int", 0, 10)}, "weak")

T("triangle_angle_kind", "cond", "a, b, c are the side lengths of a valid triangle (all positive, each side strictly less than the sum of the other two). Classify its largest angle: return 1 if the triangle is right-angled (the square of the longest side equals the sum of the squares of the other two sides), 2 if it is obtuse (the square of the longest side is greater), 0 if it is acute (smaller).", """
def triangle_angle_kind(a: int, b: int, c: int) -> int:
    requires a > 0 and b > 0 and c > 0 and a < b + c and b < a + c and c < a + b
    ensures 0 <= result <= 2
""", """
def triangle_angle_kind(a, b, c):
    x, y, z = sorted((a, b, c))
    d = x * x + y * y - z * z
    return 0 if d > 0 else (1 if d == 0 else 2)
""", """
    let z: int = max(a, b, c)
    let s: int = a * a + b * b + c * c - 2 * z * z
    if s == 0:
        return 1
    if s < 0:
        return 2
    return 0
""", [(3, 5, 4), (2, 3, 4), (5, 6, 7)], {"a": ("int", 1, 13), "b": ("int", 1, 13), "c": ("int", 1, 13)}, "weak")

T("overtime_pay", "cond", "Return the pay for hours worked at an hourly rate. On a holiday (holiday = True) every hour is paid 2 * rate. Otherwise the first 40 hours are paid at rate each, and the hours above 40 are paid at one and a half times the rate: the overtime part is (hours - 40) * rate * 3 // 2 (rounded down).", """
def overtime_pay(hours: int, rate: int, holiday: bool) -> int:
    requires 0 <= hours <= 100 and 1 <= rate <= 100
    ensures result >= hours * rate
    ensures result <= 2 * hours * rate
""", """
def overtime_pay(hours, rate, holiday):
    if holiday:
        return 2 * hours * rate
    regular = min(hours, 40)
    extra = max(hours - 40, 0)
    return regular * rate + extra * rate * 3 // 2
""", """
    if holiday:
        return hours * rate * 2
    if hours <= 40:
        return hours * rate
    return 40 * rate + (hours - 40) * rate * 3 // 2
""", [(45, 10, False), (41, 15, False), (10, 20, True)], {"hours": ("int", 20, 60), "rate": ("int", 1, 30)}, "weak")

T("order_status", "cond", "Return the status code of an order from four flags. If cancelled is True the code is 4 (cancelled), whatever the other flags. Otherwise, if the flags are inconsistent (delivered without shipped, or shipped without paid) the code is 5 (invalid). Otherwise the code is 3 if delivered, else 2 if shipped, else 1 if paid, else 0 (pending).", """
def order_status(paid: bool, shipped: bool, delivered: bool, cancelled: bool) -> int:
    ensures 0 <= result <= 5
    ensures not cancelled or result == 4
""", """
def order_status(paid, shipped, delivered, cancelled):
    if cancelled:
        return 4
    if (delivered and not shipped) or (shipped and not paid):
        return 5
    return 3 if delivered else 2 if shipped else 1 if paid else 0
""", """
    if cancelled:
        return 4
    if delivered:
        if shipped and paid:
            return 3
        return 5
    if shipped:
        if paid:
            return 2
        return 5
    if paid:
        return 1
    return 0
""", [(True, True, False, False), (False, True, False, False), (True, True, True, True)], {}, "weak")

T("parking_fee", "cond", "Return the parking fee for a stay of minutes minutes. The first 30 minutes are free. After that, every started hour (60 minutes) beyond the first 30 minutes costs 2; for example 31 to 90 minutes cost 2 and 91 to 150 minutes cost 4. The fee is capped at 20 on weekdays and at 12 on weekends (weekend = True).", """
def parking_fee(minutes: int, weekend: bool) -> int:
    requires 0 <= minutes <= 1440
    ensures 0 <= result <= 20
    ensures minutes > 30 or result == 0
""", """
def parking_fee(minutes, weekend):
    if minutes <= 30:
        return 0
    started_hours = -(-(minutes - 30) // 60)
    return min(2 * started_hours, 12 if weekend else 20)
""", """
    if minutes <= 30:
        return 0
    let hours: int = (minutes - 30 + 59) // 60
    let fee: int = 2 * hours
    let cap: int = 20
    if weekend:
        cap = 12
    if fee > cap:
        return cap
    return fee
""", [(90, False), (91, False), (600, True)], {"minutes": ("int", 0, 800)}, "weak")

T("shipping_cost", "cond", "Return the shipping cost of a parcel of weight grams sent to zone 1, 2 or 3. The base cost is 5 if weight <= 1000, 9 if 1000 < weight <= 5000, and above 5000 grams it is 9 plus 2 for every started 1000 grams beyond 5000 (so 5001 to 6000 grams cost 11). Zone 2 adds 3 and zone 3 adds 7 to the base cost (zone 1 adds nothing). Express shipping (express = True) doubles the total.", """
def shipping_cost(weight: int, zone: int, express: bool) -> int:
    requires 1 <= weight <= 30000 and 1 <= zone <= 3
    ensures result >= 5
""", """
def shipping_cost(weight, zone, express):
    if weight <= 1000:
        base = 5
    elif weight <= 5000:
        base = 9
    else:
        base = 9 + 2 * -(-(weight - 5000) // 1000)
    total = base + {1: 0, 2: 3, 3: 7}[zone]
    return 2 * total if express else total
""", """
    let cost: int = 5
    if weight > 5000:
        cost = 9 + 2 * ((weight - 5000 + 999) // 1000)
    elif weight > 1000:
        cost = 9
    if zone == 2:
        cost = cost + 3
    elif zone == 3:
        cost = cost + 7
    if express:
        cost = cost * 2
    return cost
""", [(1000, 1, False), (5001, 2, True), (3000, 3, False)], {"weight": ("int", 1, 12000), "zone": ("int", 1, 3)}, "weak")

T("is_business_day", "cond", "Days of the week are numbered 1 = Monday ... 7 = Sunday. Return True if day is a business day: Monday to Friday, and not a public holiday (holiday = True means it is a public holiday).", """
def is_business_day(day: int, holiday: bool) -> bool:
    requires 1 <= day <= 7
""", """
def is_business_day(day, holiday):
    return day <= 5 and not holiday
""", """
    if holiday:
        return False
    if day == 6 or day == 7:
        return False
    return True
""", [(5, False), (6, False), (3, True)], {"day": ("int", 1, 7)}, "weak")

T("loyalty_tier", "cond", "Return the loyalty tier of a customer: 0 (basic) if points < 1000, 1 (silver) if 1000 <= points < 5000, 2 (gold) if 5000 <= points < 20000, 3 (platinum) if points >= 20000. Customers with at least 5 years of membership move up one tier, but never above 3.", """
def loyalty_tier(points: int, years: int) -> int:
    requires points >= 0 and years >= 0
    ensures 0 <= result <= 3
    ensures years >= 5 or points >= 1000 or result == 0
""", """
def loyalty_tier(points, years):
    tier = sum(points >= t for t in (1000, 5000, 20000))
    if years >= 5:
        tier += 1
    return min(tier, 3)
""", """
    let tier: int = 0
    if points >= 20000:
        tier = 3
    elif points >= 5000:
        tier = 2
    elif points >= 1000:
        tier = 1
    if years >= 5 and tier < 3:
        tier = tier + 1
    return tier
""", [(4999, 5), (20000, 7), (999, 2)], {"points": ("int", 0, 12000), "years": ("int", 0, 10)}, "weak")

T("next_day", "cond", "Given the valid date day d of month m (1 = January ... 12 = December), where leap tells whether the year is a leap year (February then has 29 days instead of 28), return [day, month] of the following day. The day after December 31 is [1, 1] (January 1 of the next year).", """
def next_day(d: int, m: int, leap: bool) -> list[int]:
    requires 1 <= m <= 12 and 1 <= d <= 31
    requires d <= 30 or m in [1, 3, 5, 7, 8, 10, 12]
    requires m != 2 or d <= 28 or (leap and d == 29)
    ensures len(result) == 2
    ensures 1 <= result[0] <= 31 and 1 <= result[1] <= 12
""", """
def next_day(d, m, leap):
    lengths = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if d < lengths[m - 1]:
        return [d + 1, m]
    return [1, m % 12 + 1]
""", """
    let last: int = 31
    if m == 2:
        last = 29 if leap else 28
    elif m in [4, 6, 9, 11]:
        last = 30
    if d < last:
        return [d + 1, m]
    if m == 12:
        return [1, 1]
    return [1, m + 1]
""", [(28, 2, True), (28, 2, False), (31, 12, False)], {"d": ("int", 1, 31), "m": ("int", 1, 12)}, "weak")
