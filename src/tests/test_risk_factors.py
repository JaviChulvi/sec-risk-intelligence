from src.text_analysis.risk_factors import (
    BoldHeadingDetector,
    BoldRunExtractor,
    HeuristicHeadingDetector,
    RiskFactorSegmenter,
    normalize,
)


SECTION = "\n".join(
    [
        "Regulatory",
        "Our businesses are highly regulated and could be adversely affected.",
        "A" * 400,
        "B" * 400,
        "Resolving regulatory investigations can subject us to penalties.",
        "C" * 400,
        "Market",
        "Changes in interest rates can adversely affect our earnings.",
        "D" * 400,
    ]
)

BOLD_RUNS = [
    "Regulatory",
    "Our businesses are highly regulated and could be adversely affected.",
    "Resolving regulatory investigations can subject us to penalties.",
    "Market",
    "Changes in interest rates can adversely affect our earnings.",
]


def test_normalize_collapses_whitespace_and_case() -> None:
    assert normalize("  Highly   Regulated\nBusinesses ") == "highly regulated businesses"


def test_bold_detector_segments_factors_under_their_category() -> None:
    segmenter = RiskFactorSegmenter(BoldHeadingDetector(BOLD_RUNS))

    factors = segmenter.segment(SECTION)

    assert [(f.order, f.category) for f in factors] == [
        (1, "Regulatory"),
        (2, "Regulatory"),
        (3, "Market"),
    ]
    assert factors[0].heading.startswith("Our businesses are highly regulated")
    assert factors[0].body == "\n".join(["A" * 400, "B" * 400])


def test_bold_detector_treats_short_unpunctuated_runs_as_categories() -> None:
    detector = BoldHeadingDetector(BOLD_RUNS)

    assert detector.is_category("Regulatory")
    assert not detector.is_category("Changes in interest rates can adversely affect our earnings.")
    assert detector.is_heading("Changes in interest rates can adversely affect our earnings.", "")


def test_long_related_risks_heading_is_a_category() -> None:
    line = "Risks Related to Regulatory, Legal, Our Stock, and Other Matters"
    detector = BoldHeadingDetector([line])

    assert detector.is_category(line)
    assert not detector.is_heading(line, "A body paragraph")


def test_segmenter_removes_company_page_header_without_splitting_body() -> None:
    heading = "Our advertising business faces changing market conditions."
    text = "\n".join(
        [heading, "We seek more effective", "10.", "Alphabet Inc.", "monetization than alternatives."]
    )
    segmenter = RiskFactorSegmenter(
        BoldHeadingDetector([heading, "Alphabet Inc."]), company_name="Alphabet Inc."
    )

    factors = segmenter.segment(text)

    assert len(factors) == 1
    assert factors[0].body == "We seek more effective\nmonetization than alternatives."


def test_segmenter_removes_repeated_bold_running_header_inside_paragraphs() -> None:
    header = "Alphabet Inc. and Google Inc."
    first = "Our ongoing investment in new businesses is inherently risky."
    second = "We are subject to increased regulatory scrutiny."
    segmenter = RiskFactorSegmenter(
        BoldHeadingDetector([header, first, second, "Summary"]), company_name="Alphabet Inc."
    )

    factors = segmenter.segment(
        "\n".join(
            [
                first, "We invest in new businesses because", header, "they may grow.",
                header, "More body text.", second, "Regulators review", header, "our products.",
            ]
        )
    )

    assert [factor.heading for factor in factors] == [first, second]
    assert header not in factors[0].body and header not in factors[1].body
    assert factors[0].body == (
        "We invest in new businesses because\nthey may grow.\nMore body text."
    )


def test_segmenter_drops_page_break_marker_instead_of_closing_the_factor() -> None:
    heading = "Challenges to our business model may reduce our revenues and operating margins."
    next_heading = "Third parties may claim we infringe their intellectual property rights."
    # "PAGE" is bold and short: before, it became a category and cut the factor.
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([heading, next_heading, "PAGE"]))

    factors = segmenter.segment(
        "\n".join([heading, "Our business model has been", "PAGE", "challenged.", next_heading, "Claims."])
    )

    assert [factor.heading for factor in factors] == [heading, next_heading]
    assert factors[0].body == "Our business model has been\nchallenged."
    assert factors[0].category is None


def test_segmenter_keeps_bold_lines_repeated_fewer_than_three_times() -> None:
    heading = "We are highly dependent on the services of our Chief Executive Officer."
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([heading]))

    factors = segmenter.segment("\n".join([heading, f"{heading} He leads other companies."]))

    assert [factor.heading for factor in factors] == [heading]


def test_segmenter_skips_bulleted_risk_summary_before_full_factors() -> None:
    category = "Risks Related to Our Industry and Markets"
    heading = "Competition could adversely impact our results."
    text = "\n".join(
        [
            "Risk Factors Summary", category, "•Competition could adversely impact our results.",
            "Risk Factors", category, heading, "The full body of the factor.",
        ]
    )
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([category, heading]))

    factors = segmenter.segment(text)

    assert len(factors) == 1
    assert factors[0].category == category
    assert factors[0].heading == heading


def test_segmenter_splits_inline_bold_heading_and_keeps_subhead_in_body() -> None:
    heading = "Adverse economic or market conditions could harm our business."
    subheading = "Competition among platform-based ecosystems"
    detector = BoldHeadingDetector([heading, subheading])
    segmenter = RiskFactorSegmenter(detector)

    factors = segmenter.segment(
        f"{heading} Worsening conditions can reduce demand.\n"
        f"{subheading}\nOur competitors range in size."
    )

    assert len(factors) == 1
    assert factors[0].heading == heading
    assert factors[0].body == (
        "Worsening conditions can reduce demand.\n"
        "Competition among platform-based ecosystems\nOur competitors range in size."
    )


def test_segmenter_keeps_heading_repeated_at_start_of_body_in_the_same_factor() -> None:
    heading = "We are highly dependent on the services of our Chief Executive Officer."
    following = "Our insurance strategy may not protect us from all business risks."
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([heading, following]))

    factors = segmenter.segment(
        "\n".join(
            [
                heading,
                f"{heading} He also leads other companies.",
                following,
                "We self-insure some risks.",
            ]
        )
    )

    assert [factor.heading for factor in factors] == [heading, following]
    assert factors[0].body == f"{heading} He also leads other companies."


def test_title_case_heading_above_body_is_a_factor_not_a_category_or_subheading() -> None:
    # AMZN: short title-case headings without a terminal period.
    short = "We Face Intense Competition"
    medium = "Our International Operations Expose Us to a Number of Risks"
    risk_named = "We Have Foreign Exchange Risk"
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([short, medium, risk_named]))

    factors = segmenter.segment(
        "\n".join([short, "A" * 400, medium, "B" * 400, risk_named, "C" * 400])
    )

    assert [factor.heading for factor in factors] == [short, medium, risk_named]
    assert [factor.category for factor in factors] == [None, None, None]


def test_title_case_category_above_a_heading_stays_a_category() -> None:
    category = "Legal and Regulatory Risks"
    heading = "Government Regulation Is Evolving and Unfavorable Changes Could Harm Our Business"
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([category, heading]))

    factors = segmenter.segment("\n".join([category, heading, "A" * 400]))

    assert [(factor.category, factor.heading) for factor in factors] == [(category, heading)]


def test_related_risks_category_followed_by_introduction_stays_a_category() -> None:
    category = "Risks Related to Our Business and Industry"
    heading = "We may be unable to increase production of our vehicles."
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([category, heading]))

    factors = segmenter.segment(
        "\n".join([category, "You should consider these risks carefully.", heading, "A" * 400])
    )

    assert [(factor.category, factor.heading) for factor in factors] == [(category, heading)]


def test_sentence_case_subheading_stays_in_the_body() -> None:
    heading = "We face intense competition across all markets for our products and services."
    subheading = "Competition among platform-based ecosystems"
    segmenter = RiskFactorSegmenter(BoldHeadingDetector([heading, subheading]))

    factors = segmenter.segment("\n".join([heading, "A" * 400, subheading, "B" * 400]))

    assert len(factors) == 1
    assert subheading in factors[0].body


def test_short_bold_sentence_opening_a_line_is_an_inline_heading() -> None:
    previous = "Challenges to our business model may reduce our revenues and operating margins."
    short = "We face intense competition."
    detector = BoldHeadingDetector([previous, short, "as of December 31,"])
    segmenter = RiskFactorSegmenter(detector)

    factors = segmenter.segment(
        "\n".join(
            [
                f"{previous} Our business model has been challenged.",
                f"{short} We continue to experience intense competition.",
                "as of December 31, 2024 we had many competitors.",
            ]
        )
    )

    assert [factor.heading for factor in factors] == [previous, short]
    # A short bold phrase that is not a sentence does not open a factor.
    assert factors[1].body.endswith("as of December 31, 2024 we had many competitors.")


def test_bold_detector_ignores_page_furniture() -> None:
    detector = BoldHeadingDetector(
        ["Part I", "Item 1A. Risk Factors", "Summary", "ITEM 1A.", "Item 1A.Risk Factors"]
    )

    assert not detector.is_heading("Part I", "X" * 400)
    assert not detector.is_heading("Item 1A. Risk Factors", "X" * 400)
    # Item number alone on its line, with the title on the next one.
    assert not detector.is_heading("ITEM 1A.", "RISK FACTORS")
    assert not detector.is_heading("Item 1A.Risk Factors", "X" * 400)
    assert not detector.is_category("Summary")


def test_bold_detector_ignores_lines_that_are_not_bold() -> None:
    detector = BoldHeadingDetector(["Our businesses are highly regulated."])

    assert not detector.is_heading("An ordinary body sentence.", "X" * 400)


def test_bold_detector_from_html_reads_font_weight_and_tags() -> None:
    html = (
        '<div><span style="font-weight:700">Regulatory</span></div>'
        '<div><span style="font-weight:400">body text</span></div>'
        "<div><b>Bold tag heading.</b></div>"
    )

    detector = BoldHeadingDetector.from_html(html)

    assert detector.is_category("Regulatory")
    assert detector.is_heading("Bold tag heading.", "X" * 400)
    assert not detector.is_heading("body text", "X" * 400)


def test_bold_runs_read_font_div_and_p_styles() -> None:
    html = (
        '<div><font style="font-family:inherit;font-weight:bold">Font heading.</font></div>'
        '<div style="font-weight:bold">Div heading.</div>'
        '<p style="font-weight:600">Paragraph heading.</p>'
        '<p style="font-weight:normal">Body paragraph.</p>'
    )

    runs = BoldRunExtractor().extract(html)

    assert runs == ["Font heading.", "Div heading.", "Paragraph heading."]


def test_bold_runs_inherit_weight_from_the_nearest_declaration() -> None:
    html = (
        '<div style="font-weight:bold"><font style="font-size:10pt">Inherited heading.</font></div>'
        '<div style="font-weight:bold"><b style="font-weight:normal">Overridden tag.</b></div>'
        '<div style="font-weight:normal"><span><b>Tag beats ancestor.</b></span></div>'
    )

    runs = BoldRunExtractor().extract(html)

    assert runs == ["Inherited heading.", "Tag beats ancestor."]


def test_bold_container_with_normal_body_yields_only_the_bold_lead() -> None:
    heading = "Our increasing focus on services presents execution and competitive risks."
    html = (
        f'<p style="font-weight:bold">{heading}'
        '<font style="font-weight:normal"> A growing part of our business involves '
        + "cloud-based services. " * 40
        + "</font></p>"
    )

    detector = BoldHeadingDetector.from_html(html)
    factors = RiskFactorSegmenter(detector).segment(
        heading + " A growing part of our business involves " + "cloud-based services. " * 40
    )

    assert BoldRunExtractor().extract(html) == [heading]
    assert len(factors) == 1
    assert factors[0].heading == heading
    assert factors[0].body.startswith("A growing part of our business")


def test_bold_runs_join_inline_pieces_and_split_at_blocks_and_breaks() -> None:
    html = (
        '<p><font style="font-weight:bold">Risks </font>'
        '<font style="font-weight:700">Related to Our Business</font></p>'
        '<p><b>First line</b><br><b>Second line</b></p>'
        "<p><b>Before</b> plain <b>After</b></p>"
        "<script>var x = '<b>no</b>';</script><!-- <b>comment</b> -->"
    )

    runs = BoldRunExtractor().extract(html)

    assert runs == [
        "Risks Related to Our Business",
        "First line",
        "Second line",
        "Before",
        "After",
    ]


def test_bold_runs_decode_windows_1252_entities_like_html5() -> None:
    html = "<p><b>The Company&#146;s stock price is subject to volatility.</b></p>"

    detector = BoldHeadingDetector.from_html(html)

    assert detector.is_heading("The Company\u2019s stock price is subject to volatility.", "X" * 400)


def test_heuristic_detector_accepts_short_line_before_long_body() -> None:
    detector = HeuristicHeadingDetector()

    assert detector.is_heading("We may experience fluctuations in our results of operations.", "X" * 400)


def test_heuristic_detector_rejects_bullet_lead_ins_and_fragments() -> None:
    detector = HeuristicHeadingDetector()

    assert not detector.is_heading("Factors that may affect our results include:", "X" * 400)
    assert not detector.is_heading("• a bulleted risk item that is long enough to pass", "X" * 400)
    assert not detector.is_heading("or uncertain intellectual property laws apply here.", "X" * 400)
    assert not detector.is_heading("A heading with no body following it at all here.", "short")


def test_heuristic_detector_reports_no_categories() -> None:
    assert not HeuristicHeadingDetector().is_category("Regulatory")


def test_segmenter_skips_lines_before_the_first_heading() -> None:
    segmenter = RiskFactorSegmenter(BoldHeadingDetector(BOLD_RUNS))

    factors = segmenter.segment("Some introductory prose.\n" + SECTION)

    assert len(factors) == 3
    assert factors[0].category == "Regulatory"


def test_risk_factor_counts_heading_and_body() -> None:
    segmenter = RiskFactorSegmenter(BoldHeadingDetector(BOLD_RUNS))

    factor = segmenter.segment(SECTION)[2]

    assert factor.word_count == len("Changes in interest rates can adversely affect our earnings.".split()) + 1
    assert factor.sentence_count >= 1
