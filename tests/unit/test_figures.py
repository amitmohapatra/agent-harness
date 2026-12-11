"""``figures.unbacked``: the figures of an answer that nothing its model was given holds."""

from __future__ import annotations

import pytest

from trellis.harness.figures import numbers, restated, unbacked

GIVEN = (
    'sales_summary: {"rows": [{"key": "east", "value": 157733.89}, {"key": "west", "value": 216700}]}\n'
    "sku,units,price\nSKU-00012,1141,39.50\nSKU-00034,253,12.00\n"
    "stock as of 2026-10-30T09:00:00Z: 965 units, share 0.1234"
)


@pytest.mark.parametrize(
    "answer",
    [
        "East sold £157,733.89 and west £216,700.",
        "East is about £158k; west £216.7k (0.2167 million).",  # shown in thousands, millions
        "SKU-00012 sold 1,141 units at £39.50; SKU-00034 sold 253.",
        "The share is 12.3% (0.1234), counted on 2026-10-30 at 09:00.",  # a share as a percent
        "There are 3 reasons, and the top 5 are listed; 40 of 100 stores.",  # counts: not checked
        "Run AL-13 in 2026 used version v2.6.2.",  # ids, a year, a version: no figures
        "",
    ],
)
def test_a_figure_the_model_was_given_is_backed_within_its_rounding(answer: str) -> None:
    assert unbacked(answer, GIVEN) == []


def test_a_figure_worked_out_by_hand_is_named_once_as_the_answer_wrote_it() -> None:
    answer = (
        "1.09 x 0.95 = 1.0355, so east would need about £188k; that is 1.0355 again, "
        "and 373,000 in total."
    )
    assert unbacked(answer, GIVEN) == ["1.09", "0.95", "1.0355", "188", "373000"]


def test_plain_arithmetic_on_held_figures_is_checked_here_not_sent_back() -> None:
    """A difference, a share, a growth rate and a table's total of figures the answer has a
    source for are done here: right, they need no tool (four answers in ten state one); wrong,
    they match nothing and are named."""
    given = "east 653411.68 west 484723.88 north 1523104.74 south 1947395.24"
    right = (
        "East made £653,411.68 against west's £484,723.88: higher by £168,687.80, about "
        "34.8% more. With north's £1,523,104.74 and south's £1,947,395.24 the four total "
        "£4,608,635.54, an average of £1,152,158.89."
    )
    assert unbacked(right, given) == []
    wrong = right.replace("168,687.80", "186,687.80").replace("34.8%", "38.5%")
    assert unbacked(wrong, given) == ["186687.80", "38.5"]
    assert unbacked("An average of 4.7 a month.", "rows: 3, 5, 6") == ["4.7"]
    assert unbacked("An average of 4.7 a month.", "avg: 4.6667") == []  # the same, rounded


def test_numbers_are_read_through_thousands_commas_and_csv_cells() -> None:
    assert 1141.0 in numbers("SKU-00012,1141,39.50") and 39.5 in numbers("SKU-00012,1141,39.50")
    assert 157733.89 in numbers("£157,733.89") and -12.0 in numbers("a change of -12 units")
    assert numbers("on 2026-10-30 at 09:00, SKU-00012") == []


def test_a_zero_among_the_held_figures_divides_nothing() -> None:
    given = "north 0.00 south 412.50"
    assert unbacked("North made £0.00 and south £412.50; twice south is £825.00.", given) == []


def test_arithmetic_on_arithmetic_is_followed_so_far_and_no_further() -> None:
    """A figure worked from one that was itself worked out is checked too, a few steps deep
    (``PASSES``): past that it is named, and a tool computes it."""
    given = "start 100.5 factor 3.7"
    answer = (
        "It reaches 18,835.32, after 5,090.63 and 1,375.85, from 371.85: 100.5 times 3.7, "
        "and again each step."
    )
    assert unbacked(answer, given) == ["18835.32"]


def test_a_change_said_as_how_far_under_is_the_change() -> None:
    """ "4.7% under forecast": the change's size, its direction in words."""
    given = "forecast 6535, allocated 6230"
    assert unbacked("Allocated 6,230 against 6,535, about 4.7% under forecast.", given) == []
    assert unbacked("Allocated 6,230 against 6,535, about 5.7% under forecast.", given) == ["5.7"]


def test_a_change_said_as_its_size_is_the_signed_figure_it_was_given() -> None:
    """ "Margin falls by about £4,880" from a result reading -4880.38613: a fall said in words
    is its size, so the figure is held (advscen-03's answers were sent back, and scored made
    up, for restating a tool's negative change as a fall). A size no figure rounds to is still
    named."""
    given = "cut5_delta,raise5_delta\n-4880.38613,-4710.12493"
    said = "A 5% cut: margin falls by about £4,880. A 5% raise: it still falls, by £4,710."
    assert unbacked(said, given) == []
    assert unbacked(said.replace("4,880", "4,980"), given) == ["4980"]
    assert unbacked("A rise of 12.5 points.", "change: -12.5") == []


def test_a_number_too_large_for_a_float_is_no_figure_and_breaks_nothing() -> None:
    """A run of digits past what a float holds (an id, a hash, a large result's padding) is
    read as infinity: it is no figure the answer states or a tool returned, and checking an
    answer that holds one ran into ``int(inf)`` and failed the run (the matrix's large-result
    cells)."""
    huge = "9" * 400
    assert numbers(f"rows: {huge} and 12") == [12.0, 12.0]
    assert unbacked(f"It is {huge}, and 12 units.", "12 units") == []
    assert unbacked(f"It is {huge}, and £13.47.", "£12.50") == ["13.47"]  # still checked


STOCK = '{"sku": "SKU-6810", "on_hand": 1985}'


@pytest.mark.parametrize(
    ("answer", "given"),
    [
        ("SKU-6810 has 1,985 units on hand.", STOCK),  # the six cells' turn: sent back for it
        ("SKU-6810 has 1,985 units on hand.", "SKU-6810: on hand 1985 units"),
        ("About 2k units: 1.99 thousand.", STOCK),  # in thousands, as any figure
        ("SKU-6810 has 1985 units on hand.", STOCK),  # written as given
        ("Revenue was £2,024.50.", "revenue: 2024.5"),  # a decimal part
    ],
)
def test_a_year_like_quantity_the_model_was_given_backs_it_in_any_form(
    answer: str, given: str
) -> None:
    """A stock of 1985 a tool returned backs the answer's "1,985": a number the model was given
    is held whatever it looks like. Only an answer's figures are read past its years (the
    year a date says is no figure of it); the six cells of ReAct, ReAct on Deep Agents and
    Deep Agents each spent two more model calls and a shell command on "1,985"."""
    assert unbacked(answer, given) == []


def test_a_year_like_figure_nothing_given_states_is_still_named() -> None:
    assert unbacked("SKU-6810 has 1,985 units on hand.", '{"on_hand": 1958}') == ["1985"]
    assert unbacked("SKU-6810 has 2,031 units on hand.", "") == ["2031"]


def test_a_year_an_answer_names_is_no_figure_with_or_without_one_given() -> None:
    assert unbacked("Sales were best in 2024.", "") == []
    assert unbacked("Sales were best in 2024, as of 2026-10-30.", STOCK) == []


def test_a_date_a_clock_time_an_id_and_a_version_given_back_no_figure_of_the_answer() -> None:
    """Their digits are no quantity of what the model was given, so they back none of the
    answer's: a clock time's 09:30 would hold "3,000" as a share, an id's digits a quantity of
    the same digits. No held figure is lost by it: what of them an answer restates in another
    form is a day, a month, an hour or a minute (100 or less, not checked) or a year."""
    stamp = "counted 2026-10-30T09:30:00Z, took 1:45"
    assert numbers(stamp) == []
    assert unbacked("Counted on 30 October 2026 at half past 9, in 1 hour 45 minutes.", stamp) == []
    assert unbacked("They took 3,000 orders.", stamp) == ["3000"]
    assert unbacked("SKU-6810 is on v2.6.2.", "SKU-6810 runs v2.6.2") == []
    assert unbacked("There are 6,810 units.", "SKU-6810 runs v2.6.2") == ["6810"]


@pytest.mark.parametrize(
    ("answer", "given"),
    [
        (
            "El norte facturó 1.523.104,74 € y el sur 1.947.395,24 €.",
            "north 1523104.74 south 1947395.24",
        ),
        ("Die Quote liegt bei 53,45 %.", "rate: 0.5345"),
        ("Se vendieron 2.597.222 unidades.", '{"units": 2597222}'),
        ("Le panier moyen est de 39,50 €.", "avg: 39.5"),
        ("Quedan 1.141 unidades, a 39,50 € cada una.", GIVEN),  # "1.141" read as the text reads
        ("Uttar ne 12,34,567 rupaye kamaye.", "north 1234567"),  # Indian grouping, as before
        ("The total is £1,500,000.", "mi presupuesto es 1.500.000 €"),  # the user's own words
    ],
)
def test_a_figure_written_as_its_language_writes_it_is_the_figure_it_was_given(
    answer: str, given: str
) -> None:
    """A decimal comma and points between thousands (Spanish, German, Italian, French) are
    read as such: "1.523.104,74" was read as 1.523 (a figure nothing held, so the model was
    asked again for it) and "53,45 %" as 5,345."""
    assert unbacked(answer, given) == []


def test_a_figure_written_with_a_decimal_comma_is_checked_as_one_with_a_point() -> None:
    """Named when nothing holds it, as the answer's figure; worked out from held figures, it
    is checked here, as in an answer with points."""
    assert unbacked("El norte facturó 1.623.104,74 €.", "north 1523104.74") == ["1623104.74"]
    assert unbacked("Crece un 1,5 % al mes.", "") == ["1.5"]  # was 15, a count: unchecked
    given = "east 653411.68 west 484723.88"
    said = "El este facturó 653.411,68 € frente a 484.723,88 €: 168.687,80 € más, un 34,8 %."
    assert unbacked(said, given) == []
    assert unbacked(said.replace("168.687,80", "186.687,80"), given) == ["186687.80"]


def test_an_answers_number_either_way_is_read_as_the_rest_of_it_writes_numbers() -> None:
    given = "units 1234 and 1.234 kg"
    assert unbacked("Quedan 1.234 unidades a 5,50 €.", "units 1234, price 5.5") == []
    assert unbacked("Quedan 1.234 unidades a 5,50 €.", "price 5.5") == ["1234"]  # as Spanish
    assert unbacked("1.234 units at £5.50", "price 5.5") == ["1.234"]  # as English
    assert unbacked("Son 1,234 kg y 0,5 kg.", given + ", 0.5") == []  # 1,234 is 1.234 here
    assert unbacked("There are 1,234 units and 0.5 kg.", given + ", 0.5") == []


def test_what_the_model_was_given_holds_each_reading_of_a_number_and_loses_none() -> None:
    """What a model was given is read with decimal points, as ever, and a number that can be
    written with a decimal comma that way too: the user's "1.500.000 €" backs the answer's
    "£1,500,000", and a CSV's "1,57" beside "1,234" does not make that 1.234 alone."""
    assert {1234.0, 1.234} <= set(numbers("1.234 und 5,50 €"))
    assert {1500000.0, 1.5} <= set(numbers("mi presupuesto es 1.500.000 €"))
    assert {53.45, 5345.0, 53.0, 45.0} <= set(numbers("53,45 %"))
    csv = "month,orders\n1,57\n2,63\ntotal so far: 1,234"
    assert unbacked("There were 1,234 orders.", csv) == []
    assert numbers("SKU-00012,1141,39.50") == [114139.5, 1141.0, 39.5]  # as ever: no comma read
    # a CSV of decimals is no figure with a decimal comma (a recorded context's "0.866,0.4")
    assert unbacked("A sell-through of 0.4 and 0.866 of margin.", "x,0.866,0.4") == []


def test_a_flagged_figure_restated_at_the_places_the_answer_shows_is_the_same() -> None:
    assert restated("It is £4,148.5, or about £4,149.", ["4148.50"])
    assert not restated("It is £4,148.55.", ["4148.50"])  # changed
    assert not restated("I cannot compute it.", ["4148.50"])  # left out


def test_an_html_tags_digits_are_no_figures_of_an_answer() -> None:
    styled = '<td style="width:120px;background:#fde">£980.15</td>'
    assert unbacked(styled, "980.15") == []


#: A later turn's list of earlier steps (``chats``) quotes each result as JSON, its line breaks
#: escaped: the figure after one ("\n5413.0") is the model's to read, as it reads the rest — as
#: the follow-up of ``advscen-02`` was sent it, word for word.
LISTED = (
    'query_result(file_path="/large_tool_results/4c4990c7a9c77f536da0fbe0", sql="WITH top AS '
    "(SELECT * FROM result ORDER BY units_q3 DESC, sku LIMIT 50)… ok, returned "
    '"units,ordering,holding\\n3762.0,17348.57,24333.33"; query_result(…) ok, returned '
    '"units,ordering,holding\\n5413.0,9988.57,26436.75"'
)


@pytest.mark.parametrize(
    ("answer", "given"),
    [
        ("14 days orders 5,413 units against 3,762 at 7 days.", LISTED),
        # a tab, a carriage return, a quote and a unicode escape before a figure, as JSON
        # (``json.dumps``, ASCII only) writes them in a step's result or a message's blocks
        ("It is 5,413 at £9,988.57 (26,436.75).", '"a\\t5413\\r\\n\\"9988.57\\" \\u00a326436.75"'),
    ],
)
def test_a_figure_after_an_escape_of_a_json_text_is_held(answer: str, given: str) -> None:
    assert unbacked(answer, given) == []
