# -*- coding: utf-8 -*-
import os
import re
import warnings
from functools import cached_property, partial
from typing import Any, Literal, Optional, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
import pymupdf
from scipy.ndimage import find_objects, label

from .._constants import EXPECTED_COLS, QUALI_DRIVERS, REGULAR_DRIVERS
from ..drivers import Drivers
from ..models.classification import SessionEntryImport, SessionEntryObject
from ..models.driver import (
    DriverImport,
    DriverObject,
    RoundEntryImport,
    RoundEntryObject,
    TeamDriverImport,
    TeamDriverObject,
)
from ..models.foreign_key import (
    PitStopForeignKeys,
    RoundEntryForeignKeys,
    SessionEntryForeignKeys,
    SessionForeignKeys,
    TeamDriverForeignKeys,
)
from ..models.lap import LapImport, LapObject
from ..models.pit_stop import PitStopData, PitStopObject
from ..models.session import SessionImport, SessionObject
from ..utils import _pd_concat, duration_to_millisecond, time_to_timedelta
from .page import BBox, Page, ParsingError, TextBlock

PracticeSessionT = Literal['fp', 'fp1', 'fp2', 'fp3']
RaceSessionT = Literal['race', 'sprint']
QualiSessionT = Literal['quali', 'sprint_quali']

DRIVERS = Drivers(cache_dir=os.environ.get('FIADOC_CACHE_DIR', None))

WHITE_STRIP_MIN_HEIGHT = 10  # A table should end with a white strip with at least 10px height
LINE_MIN_VGAP = 5  # If two horizontal lines are vertically separated by less than 5px, they are
                   # considered to be the same line
STARTING_GRID_DPI = 300  # Enough to see the thin lines in starting grid PDFs. Higher DPI gives the
                         # same results, but is much slower
VLINE_MIN_LENGTH = 3     # In starting grid PDFs, a vertical black run of at least 3pt going down
                         # from a slot's line is the tick or the black square, not noise
                         # TODO: very bad. Shouldn't use pt as unit


class BaseParser:
    """Base class for all parsers

    Provides some common functionality, such as locating the title, getting col. positions, etc.
    Not meant to be instantiated directly, but rather to be inherited by others.
    """
    @staticmethod
    def _detect_cols(
            page: Page,
            clip: BBox,
            col_min_gap: float = 1.1,
            min_black_line_length: float = 0.9,
            get_text: bool = True
    ) -> list[TextBlock]:
        """
        Search for table header/cols. in the `clip` area

        The high-level idea is:

        1. convert the `clip` area into an image/pixel map
        2. for each character, mask it into black rectangle using `scipy.ndimage.label`. This is
           possible because all black pixels are text (sufficient and necessary). We will address
           the black table lines below
        3. merge multiple black rectangles into a single one if they are sufficiently close to
           each other, i.e. group letters into words
        4. get the text inside each block

        :param col_min_gap: Minimum vertical gap between two cols., relative to width of the median
                            thinnest char. Default is 1.1, i.e. 110% of the width of the median
                            thinnest char. E.g., we have "D", "r", "i", "v", "e", "r", some space,
                            "N", "a", "t", some space, "T", "e", "a", "m". We'd like to group them
                            into "Driver", "Nat", and "Team", etc. So for chars. vertically closer
                            than "some space", they should be grouped together. This `col_min_gap`
                            is basically how big is "some space", relative to the median thinnest
                            char. The reason to use median is because of extremely thin chars.,
                            like "." in "No.". Using the width of "." may break "Nat" into "N",
                            "a", and "t". From thin to fat, we often have ".", "I", "a", "W".
                            Usually the width of "a" is a good reference: chars. within a distance
                            of width of "a" are in considered to be in a same word, while chars.
                            farther from this width will be considered to be in two different words
        :param min_black_line_length: Minimum length of a black line, relative to the corresponding
                                      edge length of the `clip` area. Default is 0.9. That is, any
                                      black vertical lines longer than 90% of the height of `clip`,
                                      and any black horizontal lines longer than 90% of the width
                                      of `clip`, are ignored
        :param get_text: Whether to extract the text of the detected cols. Default is `True`.
                         Sometimes we only care about the location of the cols., but not the col.
                         names, e.g. locating row positions in (the rotated) lap chart PDFs. In
                         such cases, set this to `False` to save time
        :return: List of TextBlock representing the detected cols.
        """
        # Get the pixmap of `clip` area from cache
        arr: npt.NDArray[np.uint8] = page.get_pixmap_array(clip=clip, copy=True)

        # Replace rows and cols. w/ almost all black pixels with white pixels (those are lines not
        # text). After this step, all black pixels should be texts only
        """
        There are usually only three colours in the PDF: black (RGB ~= 21), white (0), and grey
        (~184 or ~232), so use RGB = 128 as a cutoff for "black"
        """
        arr[np.mean(arr < 128, axis=(1, 2)) >= min_black_line_length] = 255  # noqa: PLR2004
        arr[:, np.mean(arr < 128, axis=(0, 2)) >= min_black_line_length] = 255  # noqa: PLR2004

        # Mask text with rectangles, i.e. label connected components
        labelled, n_features = label(arr < 128)  # noqa: PLR2004
        if n_features == 0:
            return []
        slices: list[tuple[slice, slice, slice]] = sorted(find_objects(labelled),
                                                          key=lambda x: x[1].start)

        # For debug: visualise the detected slices
        # temp = arr.copy()
        # for s in slices:
        #     temp[s[0], s[1]] = [0, 0, 0]

        # Merge the rectangles/slices that are close to each other
        """
        "Close" is defined as smaller than the width of the median thinnest char., which is often
        "a". The gap between two cols. are usually very wide, except "NAT" and "ENTRANT", between
        which the gap is roughly a normal whitespace. If we pick a too wide "close", "NAT" and
        "ENTRANT" will be recognised as a single text block "NAT ENTRANT". If "close" is too
        narrow, then "NAT" may be broken into "N", "A", and "T". Generally speaking, using the
        median thinnest char.'s width (w/ ~10% buffer) satisfies both conditions.
        """
        med_char_width: float = np.median([s[1].stop - s[1].start for s in slices]) * col_min_gap
        merged_slices: list[tuple[slice, slice, slice]] = [slices[0]]
        for s in slices[1:]:
            # If the current char. is sufficiently close to the last word, then it belongs to the
            # last word
            if s[1].start - merged_slices[-1][1].stop < med_char_width:
                last = merged_slices[-1]
                merged_slices[-1] = (
                    slice(min(last[0].start, s[0].start), max(last[0].stop, s[0].stop)),
                    slice(min(last[1].start, s[1].start), max(last[1].stop, s[1].stop)),
                    last[2]
                )
            else:
                # If far from the last word, then the current char. is the start of a new word
                merged_slices.append(s)

        # For debug: visualise the detected words/merged slices
        # temp = arr.copy()
        # for s in merged_slices:
        #     temp[s[0], s[1]] = [0, 0, 0]

        # Get the text of these words
        cols: list[TextBlock] = []
        for s in merged_slices:
            l, t, r, b = page._transform_bbox(bbox=(s[1].start, s[0].start, s[1].stop, s[0].stop),
                                              from_page_bound=(0, 0, arr.shape[1], arr.shape[0]),
                                              to_page_bound=clip)
            l -= 1  # Give 1px buffer
            t -= 1
            r += 1
            b += 1
            if not get_text:  # Sometimes we only need the positions, but not the text
                cols.append(TextBlock(text='', bbox=(l, t, r, b)))
                continue
            texts = page.get_text('text', clip=(l, t, r, b), small_area=True)
            if len(texts) != 1:
                raise ParsingError(f'Expected one text block for col. name. Found {texts} inside '
                                   f'({l:.2f}, {t:.2f}, {r:.2f}, {b:.2f}) on p.{page.number} in '
                                   f'{page.file}')
            text = texts[0]
            if text.text:
                # The "/" in "KM/H" is often mis-OCRed. Manually correct it here
                if re.match(r'KM\SH', text.text):
                    text.text = 'KM/H'
                text.bbox = (l, t, r, b)
                cols.append(text)
            else:
                raise ParsingError(f'Unable to get text in the table header inside '
                                   f'({l:.2f}, {t:.2f}, {r:.2f}, {b:.2f}) on p.{page.number} in '
                                   f'{page.file}')
        return cols

    @staticmethod
    def _normalise_textblock(tbs: Any, merge_multi_tbs: bool = False) -> Optional[str | int] | Any:
        """Convert a single or a list of TextBlock into a string

        If it's not a TextBlock or a list of TextBlocks, return it directly. Otherwise:

        1. It's a single textblock, or in the list there is only one textblock, no matter it's
           normal or superscript or whatever, return its text directly
        2. If multiple textblocks are there, and only one is normal text, i.e. no strikethrough or
           superscript, return that normal one's text
        3. if multiple normal textblocks, depending on `merge_multi_tbs`, either merge their text
           together using a white space, or raise an error

        If `tbs` is None, and will return `None`. If the final returned text is pure digits, will
        convert it to `int`

        TODO: should we put this method here? Or in some other class?
        """
        if tbs is None:
            return None

        # 1.
        if isinstance(tbs, TextBlock):
            if not tbs.text:
                return None
            return int(tbs.text) if tbs.text.isdigit() else tbs.text

        # 0.
        if (not isinstance(tbs, list)) or any(not isinstance(tb, TextBlock) for tb in tbs):
            return tbs

        # 1.
        if len(tbs) == 1:
            if not tbs[0].text:
                return None
            return int(tbs[0].text) if tbs[0].text.isdigit() else tbs[0].text

        # 2.
        normal_texts = [tb.text
                        for tb in tbs
                        if (not tb.superscript) and tb.text]
        if not normal_texts:
            return None
        if len(normal_texts) == 1:
            return int(normal_texts[0]) if normal_texts[0].isdigit() else normal_texts[0]

        # 3.
        if merge_multi_tbs:
            return ' '.join([tb.text for tb in tbs if tb.text])
        raise ParsingError(f'Expected only one normal textblock. Found multiple: {tbs}')

    @staticmethod
    def _parse_penalties(file: str | os.PathLike) -> list[str]:
        """Return the raw text of each row in the "PENALTIES" table of classification PDF

        The PENALTIES table starts centred "PENALTIES" header, a black line directly below it, then
        one grey/white row. This is the same layout used by the "FASTEST LAP"/"NOT CLASSIFIED"
        tables, and it works on all classification PDFs alike.

        :param file: Path to the classification PDF
        :return: One verbatim string per penalty row. Empty list if there is no PENALTIES table
                 (the common case)
        """
        doc = pymupdf.open(file)
        try:
            # We assume PENALTIES table can appear on only one page, so when we find it, we don't
            # read the PDF any further
            for i in range(len(doc)):
                page = Page(doc[i], file=file)  # noqa: PLW2901
                penalties = page.search_for(
                    'PENALT',
                    clip=(page.w * 0.3, page.h * 0.3, page.w * 0.7, page.h)
                )
                if penalties:
                    break
            else:
                return []

            # First black line below "PENALTIES" separates the header from the penalty rows
            black_lines = page.search_for_black_lines(clip=(0, penalties[0].y1, page.w, page.h))
            if not black_lines:
                raise ParsingError('Expected at least one black line below "PENALTIES". Found '
                                   'none')
            t_body = black_lines[0]

            # The penalty rows end with a white strip below them
            white_strips = page.search_for_white_strips(clip=(0, t_body, page.w, page.h))
            if not white_strips:
                raise ParsingError('Expected at least one white strip below "PENALTIES". Found '
                                   'none')
            b_body = white_strips[0]

            # Each penalty is one grey/white row; read its text verbatim
            rows = page.search_for_grey_white_rows(clip=(0, t_body + 1, page.w, b_body + 1))
            if not rows:
                raise ParsingError('Expected at least one row in "PENALTIES" table. Found none')
            penalties = []
            for t, b in zip(rows[:-1], rows[1:]):
                tbs = page.get_text(clip=(0, t, page.w, b))
                text = ' '.join(tb.text for tb in tbs).strip()
                if text:
                    penalties.append(text)
                else:
                    raise ParsingError(f'Found no text in the row vertically between {t:.2f} and '
                                       f'{b:.2f} inside "PENALTIES" table')
            return penalties
        finally:
            doc.close()


class EntryListParser(BaseParser):
    def __init__(
            self,
            file: str | os.PathLike,
            year: int,
            round_no: int
    ):
        self.file = file
        self.year = year
        self.round_no = round_no
        self.df = self._parse()

    def _parse(self) -> pd.DataFrame:
        """
        :return: Df. with cols. of ["car_no", "driver", "nat", "team", "constructor"]
        TODO: update docstring
        """
        # Go to the page with "No.", "Driver", "Nat", "Team", and "Constructor". These col. names
        # should appear in the top half of the page
        doc = pymupdf.open(self.file)
        found = False
        page: Page
        for page in doc:
            page = Page(page, file=self.file)  # noqa: PLW2901
            top_half = (0, page.h * 0.1, page.w, page.h * 0.5)
            tb = page.get_text('text', clip=top_half, dpi=300)
            if all(i in tb[0].text for i in ['No.', 'Driver', 'Nat', 'Team', 'Constructor']):
                found = True
                break
        if not found:
            doc.close()
            raise ValueError(f'Could not find any page containing entry list table in {self.file}')

        # The table starts under the bottommost horizontal black line
        if black_lines := page.search_for_black_lines(clip=(0, 0, page.w, page.h * 0.5),
                                                      min_length=0.5):
            t_table_header = black_lines[-1] + 1  # Add 1px buffer
        else:
            doc.close()
            raise ParsingError(f'Cannot find the black line above the table header in {self.file}')

        # Table header is below the black line and above a white strip
        if white_strips := page.search_for_white_strips(clip=(0, t_table_header, page.w, page.h),
                                                        height=0.5):  # Very short white strip
            if len(white_strips) < 2:  # noqa: PLR2004
                doc.close()
                raise ParsingError(f'Expected at least two white strips below the bottommost '
                                   f'black line in {self.file}. Found: {white_strips}')
            b_table_header = white_strips[1] + 1  # 1px buffer
        else:
            doc.close()
            raise ParsingError(f'find no white strip below the table header in {self.file}')

        # Col. positions
        cols = self._detect_cols(page,
                                 clip=(0, t_table_header, page.w, b_table_header),
                                 col_min_gap=1.5,
                                 min_black_line_length=0.5)
        req_cols = EXPECTED_COLS['entry_list']['required']
        optional_cols = EXPECTED_COLS['entry_list']['optional']
        if {i.text.lower() for i in cols} < req_cols:
            raise ParsingError(f'Missing required cols. {req_cols} in {self.file}. Got: {cols}')
        if {i.text.lower() for i in cols} > req_cols | optional_cols:
            warnings.warn(f'Got unexpected cols. in {self.file}. Expected only {req_cols} and '
                          f'{optional_cols}. Got: {cols}')
        # Vertical lines separating the cols. (#84)
        # The narrowest col. is "No.", so adding a third of its width as buffer is good enough
        min_col_width = min(i.bbox[2] - i.bbox[0] for i in cols)
        vlines = [i.bbox[0] - min_col_width / 3 for i in cols] + [page.w]
        # Table header row height
        col_row_height = np.mean([i.bbox[3] - i.bbox[1] for i in cols])

        # Table ends above a sufficiently tall white strip
        if white_strips := page.search_for_white_strips(clip=(0, b_table_header, page.w, page.h),
                                                        height=col_row_height):
            b_table = white_strips[0] + 1
        else:
            doc.close()
            raise ParsingError(f'Cannot find the white strip below the table in {self.file}')

        # Row positions, identified by very short white strips between two consecutive rows
        white_strips = page.search_for_white_strips(clip=(0, b_table_header, page.w, b_table),
                                                    height=0.1)
        if not white_strips:
            raise ParsingError(f'Cannot find any white strip separating rows in the table in '
                               f'{self.file}')
        """
        We want to know the vertical gap between two rows, so we can pass it to `tol` in
        `.parse_table_by_grid()`. The white strips found above are their top positions. So between
        two consecutive white strips, there is a row plus a vertical gap to the next row.
        Therefore, vertical gap is approx. the dist. between two consecutive white strips minus the
        row height, which is already found above as `col_row_height`.
        """
        row_gap = np.mean(np.diff(white_strips)) - col_row_height
        # Exclude, if any, the topmost and bottommost white strips, if they are the white spaces
        # above and below the table
        hlines = [i + row_gap / 2 for i in white_strips[1:-1]]
        # If the top white strip is sufficiently far from the table header, then it is the white
        # space between row 0 and 1. Otherwise, it's the separator between the table header and row
        # 0, which does not need to be included
        if abs(white_strips[0] - b_table_header) > col_row_height / 2:
            hlines.insert(0, white_strips[0] - row_gap / 2)
        # Similarly for the bottom white strip
        if abs(b_table - white_strips[-1]) > col_row_height / 2:
            hlines.append(white_strips[-1] + row_gap / 2)
        hlines.insert(0, b_table_header)
        hlines.append(b_table + row_gap / 2) # Now `hlines` are horizontal lines separating rows

        # Parse the table using the grid above
        df = page.parse_table_by_grid(vlines=vlines,
                                      hlines=hlines,
                                      allow_multiple_texts_per_cell=[0],  # Allow superscripts
                                      header_included=False,
                                      tol=row_gap,
                                      check_strikeout=None)
        df.columns = [i.text.lower() for i in cols]
        df = df.rename(columns={'no.': 'car_no'})

        def identify_reserve(tbs: list[TextBlock]) -> Optional[int]:
            if len(tbs) == 1:
                return None
            if len(tbs) >= 3 or len(tbs) == 0:  # noqa: PLR2004
                raise ParsingError(f'Find none or more than two text blocks in "No." col. in '
                                   f'{self.file}: {tbs}')
            # Two text blocks. One is the car No. and the other, which is a superscript, indicates
            # reserve driver
            normal_driver: Optional[str] = None
            reserve_driver: Optional[str] = None
            for tb in tbs:
                if tb.superscript:
                    reserve_driver = tb.text
                else:
                    normal_driver = tb.text
            if (not normal_driver) or (not reserve_driver):
                raise ParsingError(f'Cannot identify normal or reserve driver in "No." col. in '
                                   f'{self.file}: {tbs}')
            return int(reserve_driver)

        df['has_reserve'] = df.car_no.apply(identify_reserve)

        # Check if we have a second table for reserve drivers, by searching for numbers in the No.
        # col. below the table
        reserve_driver_nos = [
            i for i in page.get_text('words',
                                     clip=(vlines[0], b_table + 1, vlines[1], page.h))
            if i.text.isdigit()
        ]

        # Check consistency between the reserve drivers indicated in the main table and the reserve
        # drivers we find above (#23)
        """
        We have two cases:

        1. both tables have reserve drivers
        2. the main table has some reserve drivers, but we find no reserve drivers here
        3. the main table has no reserve drivers, but we do find some here

        1. is what should happen. 2. either means the FIA doc. is wrong (see #23), or our parser
        mis-identify something. Raise a warning here. 3. means the main table missed some reserve
        drivers. This is an error for sure.
        """
        has_reserves_in_main_table = df.has_reserve.notna().any()
        reserves_found = (len(reserve_driver_nos) > 0)
        if has_reserves_in_main_table == reserves_found:  # All good
            pass
        elif has_reserves_in_main_table and (not reserves_found):
            warnings.warn(f'Found reserve drivers in the main table, but no reserve driver table '
                          f'in {self.file}. Either the FIA doc. is wrong (see #23), or our parser '
                          f'mis-identified something')
        else:
            doc.close()
            raise ParsingError(f'Reserve drivers found in the main table does not agree with'
                               f'those below the main table in {self.file}')

        # Parse the reserve driver table, if any
        if reserves_found:
            # Get the top and bottom of the reserve driver table
            """
            We can't rely on the bboxes of `reserve_driver_nos` to identify the rows, or the table
            position, because PyMuPDF returns very weird bbox if a text has superscript. Therefore,
            we still locate the table using white strips.

            The table top will be the last white strip between the main table bottom and the
            bottommost reserve driver No. We use the bottommost to make sure, even if the bbox from
            PyMuPDF is wrong, we are conservative enough to include at least the zero-th row.

            Table bottom is identified similarly: the first tall white strip below the bottommost
            reserve driver No.
            """
            if white_strips := page.search_for_white_strips(
                    clip=(0, b_table, page.w, max(i.bbox[3] for i in reserve_driver_nos)),
                    height=col_row_height
            ):
                t_reserve_table = white_strips[-1] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find the white strip above the reserve driver table '
                                   f'in {self.file}')
            if white_strips := page.search_for_white_strips(
                    clip=(0, max(i.bbox[3] for i in reserve_driver_nos), page.w, page.h),
                    height=col_row_height
            ):
                b_reserve_table = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find the white strip below the reserve driver table '
                                   f'in {self.file}')

            # Identify rows
            white_strips = page.search_for_white_strips(
                clip=(0, t_reserve_table, page.w, b_reserve_table),
                height=0.1
            )
            hlines_reserve = [i + col_row_height * 0.1 for i in white_strips[1:-1]]
            if abs(white_strips[0] - t_reserve_table) > col_row_height / 2:
                hlines_reserve.insert(0, white_strips[0])
            if abs(b_reserve_table - white_strips[-1]) > col_row_height / 2:
                hlines_reserve.append(white_strips[-1])
            hlines_reserve.insert(0, t_reserve_table)
            hlines_reserve.append(b_reserve_table)
            # TODO: add row gap to hlines_reserve, like what we do for the main table?

            # Parse the reserve driver table
            reserves_df = page.parse_table_by_grid(vlines=vlines,
                                                   hlines=hlines_reserve,
                                                   allow_multiple_texts_per_cell=[0],
                                                   header_included=False,
                                                   tol=col_row_height * 0.3,
                                                   check_strikeout=None)
            reserves_df.columns = [i.text.lower() for i in cols]
            reserves_df = reserves_df.rename(columns={'no.': 'car_no'})
            reserves_df['reserve_for'] = reserves_df.car_no.apply(identify_reserve)
            df = pd.concat([df, reserves_df], ignore_index=True)

        df = df.map(self._normalise_textblock)

        def to_json() -> list[dict]:
            """
            Create RoundEntry for each driver in the entry list, and create DriverObject for
            drivers that are not yet in Jolpica
            """
            drivers: list[dict] = []
            new_driver_objects: list[DriverObject] = []
            new_team_drivers: list[dict] = []
            if 'nat' not in df.columns:  # In case NAT is missing and we have a new driver, we can
                df['nat'] = None         # still create a DriverObject with country code = None
                warnings.warn('Col. "Nat" is missing in the entry list PDF. Will set country code '
                              'to None for any new driver')
            regular_drivers = REGULAR_DRIVERS.get(self.year, {})
            for x in df.itertuples():
                # Check if the driver exists in Jolpica. If not, create a DriverObject for him
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter('always')
                    driver_id = DRIVERS.get_driver_id(year=self.year, full_name=x.driver)
                    for warn in w:
                        if 'Creating a new driver ID' in str(warn.message):
                            new_driver_objects.append(
                                DriverObject(
                                    reference=driver_id,
                                    forename=DRIVERS.get_first_name(x.driver),
                                    surname=DRIVERS.get_last_name(x.driver),
                                    country_code=x.nat if isinstance(x.nat, str) else None
                                )
                            )

                # Always create a TeamDriver entry for non-regular drivers, regardless of whether
                # they are in or not in Jolpica DB, because they may drive for different teams
                # across rounds (e.g. Paul Aron debuted for Sauber but later drove for Alpine)
                if x.driver.lower() not in regular_drivers:
                    new_team_drivers.append(
                        TeamDriverImport(
                            object_type='TeamDriver',
                            foreign_keys=TeamDriverForeignKeys(
                                year=self.year,
                                team_reference=x.constructor,
                                driver_reference=driver_id
                            ),
                            objects=[
                                TeamDriverObject(
                                    role=2
                                )
                            ]
                        ).model_dump(exclude_unset=True)
                    )

                drivers.append(RoundEntryImport(
                    object_type='RoundEntry',
                    foreign_keys=RoundEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        team_reference=x.constructor,
                        driver_reference=driver_id
                    ),
                    objects=[
                        RoundEntryObject(
                            car_number=x.car_no
                        )
                    ]
                ).model_dump(exclude_unset=True))

            if new_driver_objects:
                warnings.warn('New drivers found in entry list PDF')
                drivers.append(DriverImport(objects=new_driver_objects)
                               .model_dump(exclude_none=True))  # Need default foreign key here so
            if new_team_drivers:                                # can't `exclude_unset`
                drivers.extend(new_team_drivers)
            return drivers

        df.to_json = to_json
        return df


class PracticeParser(BaseParser):
    def __init__(
            self,
            classification_file: str | os.PathLike,
            lap_times_file: Optional[str | os.PathLike],
            year: int,
            round_no: int,
            session: PracticeSessionT
    ):
        self.classification_file = classification_file
        self.lap_times_file = lap_times_file
        self.session = 'fp1' if session == 'fp' else session  # Sprint weekend FP renamed to FP1
        self.year = year
        self.round_no = round_no
        self._check_session()

    def _check_session(self) -> None:
        # TODO: do we need this? Isn't pydantic doing this already?
        if self.session not in get_args(PracticeSessionT):
            raise ValueError(f'Invalid session: {self.session}. Valid sessions are: '
                             f'{get_args(PracticeSessionT)}')
        return

    @cached_property
    def is_pdf_complete(self) -> bool:
        return self.lap_times_file is not None

    @cached_property
    def classification_df(self) -> pd.DataFrame:
        return self._parse_classification()

    @cached_property
    def lap_times_df(self) -> Optional[pd.DataFrame]:
        if self.lap_times_file:
            return self._parse_lap_times()
        else:
            warnings.warn('Lap times PDF is missing. Can get fastest laps ONLY from the '
                          'classification PDF')
            return self._apply_fallback_fastest_laps()

    def _parse_classification(self) -> pd.DataFrame:
        """Parse "(First/Second/Third) Practice Final Classification" PDF

        The output dataframe has columns [driver No., laps completed, total time,
        finishing position, finishing status, fastest lap time, fastest lap speed, fastest lap No.]
        """
        # Find the page with "Practice Session Classification", on which the table is located
        doc = pymupdf.open(self.classification_file)
        page: Page
        classification: Optional[list[BBox]] = None
        for page in doc:
            page = Page(page, file=self.classification_file)  # noqa: PLW2901
            top_half = (page.w * 0.1, page.h * 0.1, page.w * 0.9, page.h / 2)
            if '.pdf' in page.get_text(clip=top_half, dpi=300)[0].text:
                continue
            if classification := page.search_for('Practice Session Classification',
                                                 clip=top_half,
                                                 dpi=100):
                if len(classification) > 1:
                    doc.close()
                    raise ParsingError(f'Found more than one "Practice Session Classification" on '
                                       f'p.{page.number} in {self.classification_file}')
                break
        if not classification:
            doc.close()
            raise ParsingError(f'"Practice Session Classification" not found on any page in '
                               f'{self.classification_file}')
        page_no_str = f'p.{page.number} in {page.file}'  # For error/warning messages

        # Position of "Practice Session Classification", below which is the table
        b_classification = classification[0].y1

        # Find the first black horizontal line below "Practice Session Classification"
        if black_lines := page.search_for_black_lines(clip=(0, b_classification, page.w, page.h)):
            t_table_body = black_lines[0]  # Topmost black line below "Final Classification"
        else:
            doc.close()
            raise ParsingError(f'Cannot find the black line separating table header and table '
                               f'body below "Practice Session Classification" on {page_no_str}')

        # Get cols.
        """
        Most cols. names can be easily parsed, except "NAT" and "ENTRANT", which are very close to
        each other, and sometimes the gap between them is even smaller than the width of a car.
        Therefore, we often get the two cols. as one "NAT ENTRANT". Below we try smaller and
        smaller `col_min_gap`, until we get all expected cols. correctly. If even with a very small
        `col_min_gap` we still can't get the cols. right, then raise an error.
        """
        cols: Optional[list[TextBlock]] = None
        expected_cols = EXPECTED_COLS['fp_classification']['required']
        for col_min_gap in [1, 0.9, 0.8, 0.7, 0.6, 0.5]:
            try:
                cols = self._detect_cols(page,
                                         clip=(0, b_classification + 1, page.w, t_table_body - 1),
                                         col_min_gap=col_min_gap)
                if not cols:
                    raise ParsingError(f'Could not locate cols. in the table header on '
                                       f'{page_no_str}')
                if {i.text.lower() for i in cols} != expected_cols:
                    raise ParsingError(
                        f'Got unexpected or miss some cols. on {page_no_str}. Expected: '
                        f'{expected_cols}. Got: {[i.text for i in cols]}'
                    )
                break
            except ParsingError:
                continue
            except Exception as e:
                doc.close()
                raise e
        if (not cols) or {i.text.lower() for i in cols} != expected_cols:
            doc.close()
            raise ParsingError(
                f'Got unexpected or miss some cols. on {page_no_str}. Expected: {expected_cols}. '
                f'Got: {[i.text for i in cols]}'
            )
        vlines = [0,
                  cols[0].bbox[0] - 1,
                  (cols[0].bbox[2] + cols[1].bbox[0]) / 2,
                  cols[2].bbox[0] - 1,
                  (cols[2].bbox[2] + cols[3].bbox[0]) / 2,
                  1.5 * cols[4].l - 0.5 * cols[4].r,  # Left of "TIME" - half-width of "TIME"
                  cols[5].bbox[0],
                  cols[5].bbox[2],
                  (cols[6].bbox[2] + cols[7].bbox[0]) / 2,
                  (cols[7].bbox[2] + cols[8].bbox[0]) / 2,
                  cols[9].bbox[0],
                  cols[9].bbox[2]]
        col_row_height = np.mean([i.bbox[3] - i.bbox[1] for i in cols])

        # The first white strip below the table header, which is the bottom of the table
        if white_strips := page.search_for_white_strips(clip=(0, t_table_body, page.w, page.h),
                                                        height=col_row_height):
            b_table = min(white_strips)
        else:
            doc.close()
            raise ParsingError(f'Could not find table bottom by white strip on p.{page.number} in '
                               f'{self.classification_file}')

        # Horizontal lines separating the rows
        hlines = page.search_for_grey_white_rows(clip=(0, t_table_body + 1, page.w, b_table + 1),
                                                 min_height=col_row_height / 2)

        # Parse the table using the grid above
        # Only parse needed cols. (e.g. skip NAT, driver name, etc.) to avoid potentially expensive
        # OCR text extraction. Col. 0 is finishing position, so we `i + 1` below.
        to_parse = EXPECTED_COLS['fp_classification']['to_parse']
        parse_cols = {0} | {i + 1 for i, col in enumerate(cols) if col.text.lower() in to_parse}
        df = page.parse_table_by_grid(vlines=vlines,
                                      hlines=hlines,
                                      header_included=False,
                                      allow_multiple_texts_per_cell=[2, 4],
                                      parse_cols=parse_cols,
                                      check_strikeout=None)
        # Allow multiple text blocks in "DRIVER" col. We don't need this col. at all, so don't care
        # if it's correctly parsed, as long as the car. No. col. is correct. The same applies to
        # "ENTRANT" col. as well
        df = df.map(self._normalise_textblock, merge_multi_tbs=True)
        df.columns = ['finishing_position', 'car_no', 'driver', 'nat', 'team', 'fastest_lap_time',
                      'laps_completed', 'gap', 'int', 'avg_speed', 'fastest_lap_calender_time']
        df.fastest_lap_time = df.fastest_lap_time.apply(duration_to_millisecond)

        """
        We don't really know the finishing status of the driver from the table. E.g., in 2024
        Australian FP1, Albon crashed, but before that, he already set several valid laps, so his
        name is in the PDF, without any mark about the crash. So we set the finishing status to be
        missing for everyone, because we can't infer that from the PDF.

        And all drivers in the table will be classified, because as long as they make a lap that
        counts, they are classified and in the PDF. DNS or other not classified drivers won't be in
        the PDF in the first place.

        TODO: should we add back not classified drivers manually?
        """

        def to_json() -> list[dict]:
            return df.apply(
                lambda x: SessionEntryImport(
                    object_type='SessionEntry',
                    foreign_keys=SessionEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        session=self.session.upper(),
                        car_number=x.car_no
                    ),
                    objects=[
                        SessionEntryObject(
                            position=x.finishing_position,
                            is_classified=True,
                            status=None,
                            laps_completed=x.laps_completed,
                            fastest_lap_rank=x.finishing_position if pd.notna(x.fastest_lap_time)
                                             else None  # Finishing position is fastest lap ranking
                        )                               # as long as has a fastest lap time
                    ]
                ).model_dump(exclude_none=True, exclude_unset=True),
                axis=1
            ).tolist()

        df.to_json = to_json
        return df

    def _parse_lap_times(self) -> pd.DataFrame:
        """Parse "Practice Session Lap Times" PDF"""
        # TODO: this is identical to race lap analysis and quali. lap times parser. Consider
        #       refactor/unify them
        doc = pymupdf.open(self.lap_times_file)
        dfs = []
        page: Page
        for page in doc:
            # Find "Lap Times"
            page = Page(page, file=self.lap_times_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'
            top_half = (page.w * 0.1, page.h * 0.1, page.w * 0.9, page.h / 2)
            lap_times = page.search_for('Lap Times', clip=top_half, dpi=100)
            if len(lap_times) != 1:
                doc.close()
                raise ParsingError(f'Find none or multiple "Lap Times" on {page_no_str}')
            b_lap_times = lap_times[0].y1
            # Will use height of "Lap Times" as a reference for the white strips between drivers
            lap_times_height = lap_times[0].bbox[3] - lap_times[0].bbox[1]

            # Find the white strip immediately below "Lap Times", below which are the tables
            if white_strips := page.search_for_white_strips(clip=(0, b_lap_times, page.w, page.h)):
                t_all_drivers = white_strips[0]
            else:
                doc.close()
                raise ParsingError(f'Expect at least a white strip below "Lap Times" on '
                                   f'{page_no_str}. Found: {white_strips}')

            # Find all black horizontal lines (see RaceParser._parse_lap_analysis() for details)
            """
            One page has six tables side by side at most, and one table has one black line below
            its table header, so on average one black line occupies at most 1/6 of the page width.
            In real PDF, that 1/6 is even smaller, because there are of course some white spaces
            between tables. Therefore, we set the `min_length` to be 1/8 roughly.
            """
            black_lines = page.search_for_black_lines(clip=(0, t_all_drivers, page.w, page.h),
                                                      min_length=0.125)
            if not black_lines:
                doc.close()
                raise ParsingError(f'Could not find any black line below "Lap Times" on '
                                   f'{page_no_str}')

            # Exclude the bottommost black line, which is the footnote separator, not a table
            bottom_black_line: Optional[float] = None
            if long_black_lines := page.search_for_black_lines(
                    clip=(0, black_lines[0], page.w, page.h),
                    min_length=0.7
            ):
                black_lines = [l for l in black_lines
                               if not any(np.isclose(l, long_black_line, atol=5)
                               for long_black_line in long_black_lines)]
                bottom_black_line = long_black_lines[0]
            if not black_lines:
                doc.close()
                raise ParsingError(f'Could not find any black line below "Lap Times" on '
                                   f'{page_no_str}')

            # Find vertical white spaces separating the three side-by-side drivers. These white
            # strips should be relatively tall. We use half of the "Lap Times" height as the
            # threshold here
            if len(black_lines) == 1:    # If only one row of drivers on the page, then the bottom
                b_page_content = page.h  # of the search area is page bottom, excl. footnote
                if bottom_black_line:
                    b_page_content = bottom_black_line - 1
                    if page_no_text := page.search_for(
                            f'Page {page.number + 1} of',
                            clip=(0, black_lines[-1], page.w, b_page_content),
                    ):
                        b_page_content = min(b_page_content, page_no_text[0].y0 - 1)
                clip = (page.h - b_page_content, 0, page.h - black_lines[0] + 1, page.w)
            else:
                clip = (page.h - black_lines[-1] + 1, 0, page.h - black_lines[0] + 1, page.w)
            """
            What does the `+1` do in the `clip` above? `page.h - black_lines[-1] + 1` is the
            location of black line between the table header and body of the next table. We don't
            want to include that black line in the search area, so plus 1px buffer to exclude it.
            Similarly, for `page.h - black_lines[0] + 1`, which is the black line between the table
            header and body of the table currently being parsed. We want to include the black
            lines, because we want to use them to locate the tables. That's why we add 1px buffer
            to include them. Usually the buffer and the black lines don't matter, because the table
            body alone can identify the location of a table; we don't need the black lines. But in
            case where a driver has no lap at all, e.g. 2026 Australian FP1 Alonso, the black lines
            are the only thing to locate a table, so must make sure to include them.
            """
            page.set_rotation(90)
            driver_separators = page.search_for_white_strips(clip=clip,
                                                             height=lap_times_height * 0.5)
            page.set_rotation(0)
            # A driver has at least one table, so at least two white strips: one to the left of the
            # table and the other to the right of it
            if len(driver_separators) < 2:  # noqa: PLR2004
                doc.close()
                raise ParsingError(f'Expect at least two vertical white strips separating drivers '
                                   f'on {page_no_str}. Found: {driver_separators}')
            elif len(driver_separators) > 4:  # noqa: PLR2004
                doc.close()
                raise ParsingError(f'Expect at most four white strips separating drivers on '
                                   f'{page_no_str}. Found: {driver_separators}')

            # Each line should be the separator between a table header and its body, so use these
            # black lines to locate the tables
            for black_line in black_lines:
                # Table header is vertically between the first and second white strips above the
                # black line
                white_strips = page.search_for_white_strips(clip=(0, 0, page.w, black_line),
                                                            height=lap_times_height / 3)
                if len(white_strips) < 2:  # noqa: PLR2004
                    doc.close()
                    raise ParsingError(f'Found one or no white strip above the black line at '
                                       f'{black_line} on {page_no_str}: {white_strips}. Expected '
                                       f'at least two')
                t_driver = white_strips[-2] + 1
                t_table_header = white_strips[-1] + 1

                # Bottom of the table header is the very thin white strip above the black line
                if white_strip := page.search_for_white_strips(
                        clip=(0, t_table_header, page.w, black_line),
                        height=1
                ):
                    b_table_header = white_strip[-1] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Could not find any white strip separating table header'
                                       f'and body around {black_line} on {page_no_str}')

                # The shared bottom of all tables in the row is the white strip below black line
                if white_strips := page.search_for_white_strips(
                        clip=(0, black_line, page.w, page.h)
                ):
                    b_tables = white_strips[0] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Could not find any white strip below the black line at '
                                       f'{black_line} on {page_no_str}')

                # Parse each of the three side by side drivers' tables
                for l_driver, r_driver in zip(driver_separators[:-1], driver_separators[1:]):
                    l_driver += 1  # noqa: PLW2901
                    r_driver += 1  # noqa: PLW2901

                    # Get the driver name and car No.
                    driver = page.get_text(clip=(l_driver, t_driver, r_driver, t_table_header))
                    # Skip if no driver. E.g., four tables on a page. The second row only has one
                    # table, so should skip two in the second row
                    if (not driver) or (not ''.join(i.text for i in driver)):
                        continue
                    if match := re.match(r"^(\d+)\s+[A-Za-z'‘’ ]+$", driver[0].text):  # O'Ward
                        car_no = int(match.group(1))
                    else:
                        doc.close()
                        raise ParsingError(f'Could not parse car No. in '
                                           f'({l_driver:.2f}, {t_driver:.2f}, {t_driver:.2f}, '
                                           f'{t_table_header:.2f}) on {page_no_str}: {driver}')

                    # Find the thin vertical white strip separating two tables of the driver
                    page.set_rotation(90)
                    table_separators = page.search_for_white_strips(
                        clip=(page.h - b_tables, l_driver, page.h - t_table_header, r_driver),
                        height=1
                    )
                    page.set_rotation(0)
                    if np.isclose(table_separators[0], l_driver, atol=5):   # Don't need driver
                        table_separators.pop(0)                             # separators here. Will
                    if np.isclose(table_separators[-1], r_driver, atol=5):  # add back manually
                        table_separators.pop(-1)                            # later
                    if table_separators:
                        table_separators.insert(0, l_driver)
                        table_separators.append(r_driver)
                    else:
                        table_separators = [l_driver, r_driver]

                    # Parse each of the two tables of the driver
                    for l_table, r_table in zip(table_separators[0:-1], table_separators[1:]):
                        # Refine table bottom
                        """
                        `b_tables` above is the shared table bottom of all tables in this row. Here
                        we want to get a more precised table bottom for this very table, so the
                        table rows can be more accurately located. Note that we use `b_tables + 10`
                        below when searching for table bottom. This buffer is added to make sure
                        the white strip is included.
                        """
                        if white_strip := page.search_for_white_strips(
                            clip=(l_table, b_table_header + 1, r_table, b_tables + 10),
                            height=lap_times_height / 3
                        ):
                            b_table = white_strip[0] + 1
                        else:
                            doc.close()
                            raise ParsingError(
                                f'Could not find any white strip below the table in ('
                                f'{l_table:.2f}, {b_table_header:.2f}, {r_table:.2f}, '
                                f'{b_tables:.2f}) on {page_no_str}'
                            )

                        # Get table header
                        cols = self._detect_cols(
                            page,
                            clip=(l_table, t_table_header, r_table, b_table_header),
                            col_min_gap=3,
                            min_black_line_length=0.5
                        )
                        if ((len(cols) != 2)  # noqa: PLR2004
                                or (cols[0].text != 'NO')
                                or (cols[1].text != 'TIME')):
                            raise ParsingError(
                                f'Expected "NO" and "TIME" cols. in ({l_table:.2f}, '
                                f'{t_table_header:.2f}, {r_table:.2f}, {b_table_header:.2f}) on '
                                f'{page_no_str}. Got: {cols}'
                            )
                        l_table = cols[0].l - 1  # More accurate left boundary  # noqa: PLW2901

                        # Vertical lines separating the two cols.
                        vlines = [l_table, cols[0].r, (cols[0].r + cols[1].l) / 2, r_table]

                        # Horizontal lines are located by the grey and white rows
                        hlines = page.search_for_grey_white_rows(
                            clip=(l_table, b_table_header + 1, r_table, b_table),
                            min_height=np.mean([i.b - i.t for i in cols]) / 2,
                            min_width=0.5
                        )

                        # Parse the table
                        check_strikeout = EXPECTED_COLS['fp_lap_times']['to_check_strikeout']
                        check_strikeout = [i + 1 for i, c in enumerate(cols)
                                           if c.text.lower() in check_strikeout]
                        df = page.parse_table_by_grid(vlines=vlines,
                                                      hlines=hlines,
                                                      header_included=False,
                                                      check_strikeout=check_strikeout or None)
                        if df.empty:
                            continue
                            # TODO: raise a warning here, as we found a driver with zero lap?
                        df.columns = ['lap_no', 'pit', 'lap_time']
                        df['lap_time_deleted'] = df.lap_time.apply(lambda x: x.strikeout is True)
                        df = df.map(self._normalise_textblock)
                        df['pit'] = (df.pit == 'P')
                        df['car_no'] = car_no
                        dfs.append(df)

        # Clean up
        df = pd.concat(dfs, ignore_index=True)
        df = df[df.lap_no != 1]  # First lap's lap time is calendar time of the lap, not lap time
        df.car_no = df.car_no.astype(int)
        df.lap_time = df.lap_time.apply(duration_to_millisecond)

        # Check if fastest lap here is the same as that in classification PDF
        classification_df = self.classification_df[['car_no', 'fastest_lap_time']]
        # TODO: `True vs != False` below ??
        temp = (df[(df.lap_time_deleted == False) & (df.pit != True)]  # noqa: E712
                .assign(lap_time_milliseconds=lambda x: x.lap_time.str['milliseconds'])
                .sort_values(['car_no', 'lap_time_milliseconds'], ascending=True)
                .groupby('car_no', as_index=False)
                .first()[['car_no', 'lap_no', 'lap_time']]
                .merge(classification_df[classification_df.fastest_lap_time.notna()],
                       on='car_no',  # The above `.notna()` excludes drivers without any valid lap
                       how='outer',  # time, e.g. 2024 Azerbaijan FP1 Ocon
                       validate='1:1',
                       indicator=True))
        # TODO: what if a driver has two laps with identical fastest lap time? Label the first one
        #       as the fastest lap and second as not?
        if (temp._merge != 'both').any():
            warnings.warn(f'Found some cars only appearing in one but not both of the lap times '
                          f'and classification PDFs. Can be a parsing error:\n'
                          f'{temp[temp._merge != "both"].to_string(index=False)}')
            """
            TODO: check for other laps vs classification checks
            We raise a warning rather than an error here because a driver can have valid laps but
            no fastest lap. E.g., Perez in 2026 Australian FP2: out lap, in lap. Both laps are
            valid, but both go from or into the pit, so no fastest lap. A better check would be
            using the colour info. in the lap times PDF, as the fastest lap should be in green.
            """
        temp = temp[temp._merge == 'both']
        if (temp.lap_time != temp.fastest_lap_time).any():
            diff = temp[temp.lap_time != temp.fastest_lap_time]
            raise AssertionError(f'Fastest lap time in lap times PDF does not match the one in '
                                 f'classification PDF\n:{diff.to_string(index=False)}')

        # Create the indicator for fastest lap
        df = df.merge(temp[['car_no', 'lap_no']],
                      on=['car_no', 'lap_no'],
                      how='left',
                      validate='m:1',
                      indicator=True)
        df['is_fastest_lap'] = (df._merge == 'both')
        del df['_merge']

        def to_json() -> list[dict]:
            temp = df.copy()
            temp['lap'] = temp.apply(
                lambda x: LapObject(
                    number=x.lap_no,
                    time=x.lap_time,
                    is_deleted=x.lap_time_deleted,
                    is_entry_fastest_lap=x.is_fastest_lap
                    # TODO: why no pit field??
                ),
                axis=1
            )
            temp = temp.groupby('car_no')[['lap']].agg(list).reset_index()
            temp['session_entry'] = temp.car_no.map(
                lambda x: SessionEntryForeignKeys(
                    year=self.year,
                    round=self.round_no,
                    session=self.session,
                    car_number=x
                )
            )
            return temp.apply(
                lambda x: LapImport(
                    object_type='Lap',
                    foreign_keys=x.session_entry,
                    objects=x.lap
                ).model_dump(exclude_unset=True),
                axis=1
            ).tolist()

        df.to_json = to_json  # TODO: bad practice
        return df

    def _apply_fallback_fastest_laps(self) -> pd.DataFrame:
        """
        Get fastest laps (and no other lap at all) from classification PDF, in case lap times PDF
        is not available.
        """
        fastest_laps = self.classification_df[['car_no', 'fastest_lap_time']].dropna(how='any')

        def to_json() -> list[dict]:
            return fastest_laps.apply(
                lambda x: LapImport(
                    object_type='Lap',
                    foreign_keys=SessionEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        session=self.session,
                        car_number=x.car_no
                    ),
                    objects=[
                        LapObject(
                            number=None,  # can't know the lap No. from classification PDF
                            time=x.fastest_lap_time,
                            is_deleted=False,
                            is_entry_fastest_lap=True
                        )
                    ]
                ).model_dump(exclude_unset=True),
                axis=1
            ).tolist()

        fastest_laps.to_json = to_json  # TODO: bad practice
        return fastest_laps


class RaceParser(BaseParser):
    def __init__(
            self,
            classification_file: str | os.PathLike,
            lap_analysis_file: Optional[str | os.PathLike],
            history_chart_file: Optional[str | os.PathLike],
            lap_chart_file: Optional[str | os.PathLike],
            sector_analysis_file: Optional[str | os.PathLike],
            year: int,
            round_no: int,
            session: RaceSessionT
    ):
        self.classification_file = classification_file
        self.lap_analysis_file = lap_analysis_file
        self.history_chart_file = history_chart_file
        self.lap_chart_file = lap_chart_file
        self.sector_analysis_file = sector_analysis_file
        self.session = session
        self.year = year
        self.round_no = round_no
        self._check_session()
        # self._cross_validate()

    @cached_property
    def classification_df(self) -> pd.DataFrame:
        return self._parse_classification()

    @cached_property
    def starting_grid(self) -> pd.DataFrame:
        """
        A bit confusing here. We get the starting grid from lap chart PDF. And we need the same PDF
        for lap times. So need to parse lap chart PDF twice, which is slow. To save time, we only
        parse it once in `self._parse_lap_times()`, and in this method we save the starting grid
        to the attribute `self.starting_grid`. There is something wrong/redundant here. Not fixed

        TODO: refactor
        """
        if not self.lap_chart_file:
            raise FileNotFoundError('Lap chart PDF is missing. Cannot get starting grid')
        _ = self.lap_times_df
        return self.starting_grid

    @cached_property
    def lap_times_df(self) -> pd.DataFrame:
        self.starting_grid = None
        return self._parse_lap_times()

    @cached_property
    def session_df(self) -> pd.DataFrame:
        return self._parse_race_distance()

    def _check_session(self) -> None:
        """Check that the input session is valid. Raise an error otherwise"""
        if self.session not in get_args(RaceSessionT):
            raise ValueError(f'Invalid session: {self.session}. '
                             f'Valid sessions are: {get_args(RaceSessionT)}')
        return

    def _parse_classification(self) -> pd.DataFrame:
        """Parse "Race/Sprint Race Final Classification" PDF

        The output dataframe has cols. [driver No., laps completed, total time,
        finishing position, finishing status, fastest lap time, fastest lap speed, fastest lap No.]
        """
        # Find the page with "Final Classification", on which the table is located
        doc = pymupdf.open(self.classification_file)
        page: Page
        classification: Optional[list[TextBlock]] = None
        for page in doc:
            page = Page(page, file=self.classification_file)  # noqa: PLW2901
            top_half = (page.w * 0.1, page.h * 0.1, page.w * 0.9, page.h * 0.3)
            if '.pdf' in page.get_text()[0].text:  # Fix #59
                continue
            classification = page.search_for('Final Classification', clip=top_half, dpi=100)
            if classification:
                break
            classification = page.search_for('Provisional Classification', clip=top_half, dpi=100)
            if classification:
                warnings.warn('Found and using provisional classification, not the final one')
                break
        if not classification:
            doc.close()
            raise ParsingError(f'"Final Classification" or "Provisional Classification" not found '
                               f'on any page in {self.classification_file}')
        page_no_str = f'p.{page.number} in {page.file}'

        # Bottom position of "Final Classification", below which is the table header/col. names
        b_classification = classification[0].y1

        # Locate the first long black horizontal line below "Final Classification". This is the
        # line separating the table header and table body
        if black_lines := page.search_for_black_lines(clip=(0, b_classification, page.w, page.h)):
            t_table_body = black_lines[0]
        else:
            doc.close()
            raise ParsingError(f'Cannot find the black line separating table header and table '
                               f'body below "Final Classification" on {page_no_str}')

        # Get cols.
        cols = self._detect_cols(page,
                                 clip=(0, b_classification + 1, page.w, t_table_body - 1),
                                 col_min_gap=1)
        if not cols:
            doc.close()
            raise ParsingError(f'Could not locate cols. in the table header on {page_no_str}')
        req_cols = EXPECTED_COLS['race_classification']['required']
        col_names_lower = {i.text.lower() for i in cols}
        if not req_cols.issubset(col_names_lower):
            doc.close()
            raise ParsingError(f'Got unexpected or miss some cols. on {page_no_str}. Expected: '
                               f'{req_cols}. Got: {[i.text for i in cols]}')
        vlines = [0,
                  cols[0].bbox[0] - 1,
                  (cols[0].bbox[2] + cols[1].bbox[0]) / 2,
                  cols[2].bbox[0] - 1,
                  (cols[2].bbox[2] + cols[3].bbox[0]) / 2,
                  cols[4].bbox[0],
                  cols[4].bbox[2],
                  (cols[5].bbox[2] + cols[6].bbox[0]) / 2,
                  (cols[6].bbox[2] + cols[7].bbox[0]) / 2,
                  (cols[7].bbox[2] + cols[8].bbox[0]) / 2,
                  (cols[8].bbox[2] + cols[9].bbox[0]) / 2,
                  (cols[9].bbox[2] + cols[10].bbox[0]) / 2,
                  (cols[10].bbox[2] + cols[11].bbox[0]) / 2,
                  cols[11].bbox[2] + 1]
        col_row_height = np.mean([i.bbox[3] - i.bbox[1] for i in cols])

        # Find the first white strip below the table header. This is the bottom of the table
        if white_strips := page.search_for_white_strips(clip=(0, t_table_body, page.w, page.h),
                                                       height=col_row_height / 2):
            b_table = white_strips[0] + 1
        else:
            doc.close()
            raise ParsingError(f'Could not find table bottom by white strip on {page_no_str}')

        # Horizontal lines separating the rows
        hlines = page.search_for_grey_white_rows(clip=(0, t_table_body + 1, page.w, b_table + 1),
                                                 min_height=col_row_height / 2)

        # Parse the table using the grid above
        # Only parse needed cols. (e.g. skip driver, nat, entrant, int, km/h) to avoid potentially
        # expensive text extraction. Col. 0 is finishing position, so we `i + 1` below.
        to_parse = EXPECTED_COLS['race_classification']['to_parse']
        parse_cols = {0} | {i + 1 for i, col in enumerate(cols) if col.text.lower() in to_parse}
        df = page.parse_table_by_grid(vlines=vlines,
                                      hlines=hlines,
                                      allow_multiple_texts_per_cell=[2, 4],
                                      parse_cols=parse_cols,
                                      check_strikeout=None,
                                      header_included=False)
        df.columns = ['finishing_position', 'car_no', 'driver', 'nat', 'team', 'laps_completed',
                      'time', 'gap', 'int', 'avg_speed', 'fastest_lap_time', 'fastest_lap_no',
                      'points']
        df = df.map(self._normalise_textblock, merge_multi_tbs=True)  # TODO: `merge_multi_tbs`
        """
        `allow_multiple_texts_per_cell` is turned on for string cols.: driver name and team name.
        Because if the input PDF is an image, e.g. 2025 Austrian race, then OCR may break a phrase
        into two or more text blocks, e.g. "George RUSSELL" to "George" and "RUSSELL". We don't
        need these cols. anyways, so just allow multiple text blocks in those cols., and also allow
        `merge_multi_tbs` in `self._normalise_textblock` to merge them into one string.
        """

        # Check if there is a "NOT CLASSIFIED" table below the main table
        not_classified = page.search_for(
            'NOT CLASSIFIED',
            clip=(page.w * 0.4, b_table + 1, page.w * 0.6, page.h * 0.95),
            dpi=300
        )
        # If yes, repeat the above for the "NOT CLASSIFIED" table
        if not_classified:
            if black_lines := page.search_for_black_lines(
                    clip=(0, not_classified[0].y1, page.w, page.h)
            ):
                t_table_body = black_lines[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find the black line separating table header and table '
                                   f'body for "NOT CLASSIFIED" on {page_no_str}')
            if white_strips := page.search_for_white_strips(
                    clip=(0, t_table_body, page.w, page.h),
                    height=col_row_height / 2
            ):
                b_table = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(
                    f'Could not find the bottom of "NOT CLASSIFIED" table by white strip on '
                    f'{page_no_str}'
                )
            hlines = page.search_for_grey_white_rows(clip=(0, t_table_body, page.w, b_table),
                                                     min_height=col_row_height / 3)
            not_classified = page.parse_table_by_grid(vlines=vlines,
                                                      hlines=hlines,
                                                      allow_multiple_texts_per_cell=[2, 4],
                                                      parse_cols=parse_cols,
                                                      check_strikeout=None,
                                                      header_included=False)
            not_classified.columns = df.columns
            not_classified.position = None  # No finishing position for unclassified drivers
            not_classified = not_classified.map(self._normalise_textblock, merge_multi_tbs=True)
        else:
            # No unclassified drivers
            not_classified = pd.DataFrame(columns=df.columns)

        # Repeat the same for "DISQUALIFIED" table, if any
        disqualified = page.search_for(
            'DISQUALIFIED',
            clip=(page.w * 0.4, b_table + 1, page.w * 0.6, page.h * 0.95),
            dpi=300
        )
        if disqualified:
            if black_lines := page.search_for_black_lines(
                    clip=(0, disqualified[0].y1, page.w, page.h)
            ):
                t_table_body = black_lines[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find the black line separating table header and table '
                                   f'body for "disqualified" on {page_no_str}')
            if white_strips := page.search_for_white_strips(
                    clip=(0, t_table_body, page.w, page.h),
                    height=col_row_height / 2
            ):
                b_table = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(
                    f'Could not find the bottom of "disqualified" table by white strip on '
                    f'{page_no_str}'
                )
            hlines = page.search_for_grey_white_rows(clip=(0, t_table_body, page.w, b_table),
                                                     min_height=col_row_height / 3)
            disqualified = page.parse_table_by_grid(vlines=vlines,
                                                    hlines=hlines,
                                                    allow_multiple_texts_per_cell=[2, 4],
                                                    parse_cols=parse_cols,
                                                    check_strikeout=None,
                                                    header_included=False)
            disqualified.columns = df.columns
            disqualified.position = None  # No finishing position for disqualified drivers
            disqualified = disqualified.map(self._normalise_textblock, merge_multi_tbs=True)
        else:
            # No unclassified drivers
            disqualified = pd.DataFrame(columns=df.columns)

        df['is_classified'] = True # Set all drivers from the main table as classified
        not_classified['finishing_status'] = 11  # TODO: should clean up the code later
        not_classified['is_classified'] = False
        disqualified['finishing_status'] = 20    # TODO: should clean up the code later
        disqualified['is_classified'] = False
        df = _pd_concat([df, not_classified, disqualified])

        # Clean up finishing status, e.g. is lapped? Is DSQ?
        df.loc[df.gap.fillna('').str.contains('LAP', regex=False), 'finishing_status'] = 1
        df.loc[(df.finishing_position == 'DNF') | (df.gap == 'DNF'), 'finishing_status'] = 11
        df.loc[(df.finishing_position == 'DQ') | (df.gap == 'DQ'), 'finishing_status'] = 20
        df.loc[(df.finishing_position == 'DNS') | (df.gap == 'DNS'), 'finishing_status'] = 30
        # TODO: clean up the coding
        # TODO: check how the PDF labels DQ? In the position col. or in the GAP col.? 2023 vs 2024

        # Add finishing position for DNF and DSQ drivers
        """
        For "usual" finishes, it's the finishing position in the PDF. If it's DNF, then put them
        after the usual finishes, and the relative order of DNF's is the same as their order in the
        PDF. Finally, DSQ drivers are in the end. Their relative order is also the same as in the
        PDF.
        """
        df.loc[df.finishing_position != 'DQ', 'temp'] = df.finishing_position
        df.temp = df.temp.astype(float)
        df.loc[df.finishing_position != 'DQ', 'temp'] \
            = df.loc[df.finishing_position != 'DQ', 'temp'].ffill() \
            + df.loc[df.finishing_position != 'DQ', 'temp'].isna().cumsum()
        df = df.sort_values(by='temp')
        df.temp = df.temp.ffill() + df.temp.isna().cumsum()
        df.finishing_position = df.temp.astype(int)
        del df['temp']

        df.car_no = df.car_no.astype(int)
        df.laps_completed = df.laps_completed.astype(float)  # TODO: why cast to float?
        df.time = df.time.apply(duration_to_millisecond)
        # TODO: gap to the leader is to be cleaned later, so we can use it for cross validation
        # TODO: is the `.fillna(0)` safe? See 2024 Brazil race Hulkenberg

        # Rank fastest laps
        """
        TODO: these need some serious cleaning.

        1. handling missing values, e.g. crash on/before finishing lap 1, so there is no fastest
           lap time to begin with
        2. proper ranking: currently we rank by lap time. If same, then rank by lap No. What if
           multiple drivers all set a same fastest lap time on the same lap? Need to combine the
           precise lap finishing calendar time (from other PDFs) with the lap time to rank them
           properly
        """
        # df.fastest_lap_time = pd.to_timedelta(df.fastest_lap_time)
        df.fastest_lap_no = df.fastest_lap_no.astype(float)
        df['fastest_lap_rank'] = df \
            .sort_values(by=['fastest_lap_time', 'fastest_lap_no'], ascending=[True, True]) \
            .groupby('car_no', sort=False) \
            .ngroup() + 1
        df.loc[df.fastest_lap_time.isna(), 'fastest_lap_rank'] = None

        # Fill in some default values
        df = df.fillna({'points': 0, 'finishing_status': 0})
        df.finishing_status = df.finishing_status.astype(int)

        # Merge in starting grid from lap chart PDF
        try:
            df = df.merge(self.starting_grid, on='car_no', how='left')
        except:  # TODO: dirty catch  # noqa: E722
            df['starting_grid'] = None

        def to_json() -> list[dict]:
            return df.apply(
                lambda x: SessionEntryImport(
                    object_type='SessionEntry',
                    foreign_keys=SessionEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        session=self.session,
                        car_number=x.car_no
                    ),
                    objects=[
                        SessionEntryObject(
                            position=x.finishing_position,
                            is_classified=x.is_classified,
                            status=x.finishing_status,
                            points=x.points,
                            time=x.time,
                            laps_completed=x.laps_completed
                                           if pd.notna(x.laps_completed)
                                           else None,
                            fastest_lap_rank=x.fastest_lap_rank if pd.notna(x.fastest_lap_time)
                                             else None,
                            grid=x.starting_grid
                            # TODO: replace the rank with missing or -1 in self.classification_df
                        )
                    ]
                ).model_dump(exclude_none=True, exclude_unset=True),
                axis=1
            ).tolist()

        df.to_json = to_json
        return df

    def _parse_race_distance(self) -> pd.DataFrame:
        """Get the #. of laps and race distance from classification PDF

        They are in the grey rect. above the table, e.g. "Race Final Classification after 53 Laps
        - 306.720 km". The distance is the actual distance covered, which is not necessarily #. of
        laps times the circuit length, as the start line and finish line can be different

        :return: One-row df. with cols. [n_laps_completed, dist_completed (in km)], e.g.
                 [53, 306.72]
        """
        # Find the page with "Final/Provisional Classification", in the same way as
        # `._parse_classification`
        doc = pymupdf.open(self.classification_file)
        try:
            page: Page
            classification: Optional[list[TextBlock]] = None
            for page in doc:
                page = Page(page, file=self.classification_file)  # noqa: PLW2901
                top_half = (page.w * 0.1, page.h * 0.1, page.w * 0.9, page.h * 0.3)
                if '.pdf' in page.get_text()[0].text:
                    continue
                classification = page.search_for('Final Classification', clip=top_half, dpi=100)
                if classification:
                    break
                classification = page.search_for('Provisional Classification', clip=top_half,
                                                  dpi=100)
                if classification:
                    break
            if not classification:
                raise ParsingError(f'"Final Classification" or "Provisional Classification" not '
                                   f'found on any page in {self.classification_file}')
            page_no_str = f'p.{page.number} in {page.file}'

            # Get the text of the entire line where "Final Classification" is
            clip = (0, classification[0].y0 - 1, page.w, classification[0].y1 + 1)
            text = ' '.join(tb.text for tb in page.get_text('text', clip=clip, dpi=300))

            # Get #. of laps and distance
            """
            Some PDFs are images to we have to OCR them. This involves some mistakes like
            misreading "0" as "O" (#99, or 2025 Austrian). Thus we allow all digits as well as "o"
            and "O" below, from the second digit onwards, as the first digit is always non-zero.
            """
            laps = re.findall(r'(\d[\dOo]*)\s*Laps?\b', text, flags=re.IGNORECASE)
            distance = re.findall(r'(\d[\dOo]*\.[\dOo]+)\s*km\b', text, flags=re.IGNORECASE)
            if (len(laps) != 1) or (len(distance) != 1):
                raise ParsingError(f'Expected exactly one #. of laps and one race distance in the '
                                   f'grey rect. on {page_no_str}. Found: {text}')
        finally:
            doc.close()
        o_to_zero = str.maketrans('Oo', '00')
        df = pd.DataFrame({'n_laps_completed': [int(laps[0].translate(o_to_zero))],
                           'dist_completed': [float(distance[0].translate(o_to_zero))]})

        def to_json() -> list[dict]:
            return df.apply(
                lambda x: SessionImport(
                    object_type='Session',
                    foreign_keys=SessionForeignKeys(year=self.year, round=self.round_no),
                    objects=[
                        SessionObject(
                            type='R' if self.session == 'race' else 'SR',
                            completed_laps=x.n_laps_completed,
                            completed_distance=x.dist_completed
                        )
                    ]
                ).model_dump(exclude_none=True, exclude_unset=True),
                axis=1
            ).tolist()

        df.to_json = to_json
        return df

    def _parse_history_chart(self) -> pd.DataFrame:
        doc = pymupdf.open(self.history_chart_file)
        dfs = []
        page: Page
        for page in doc:
            # Each page can have multiple (usually five) tables, all of which begins from the same
            # top y-position. The table headers are vertically bounded between "History Chart" and
            # a black line below the table header
            page = Page(page, file=self.history_chart_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            history_chart = page.search_for('History Chart', clip=top_half, dpi=100)
            if len(history_chart) != 1:
                doc.close()
                raise ParsingError(f'Find none or multiple "History Chart" on {page_no_str}')
            t_table_header = history_chart[0].y1 + 1
            if black_lines := page.search_for_black_lines(
                    clip=(0, t_table_header, page.w, page.h),
                    min_length=0.15  # Five tables in total, so each table occupies 20% of the page
            ):                       # width. We give 5% buffer, so `min_length` is set to 15%
                b_table_header = black_lines[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find any black line below "History Chart" on '
                                   f'{page_no_str}')

            # All tables end above a sizable white strip
            if white_strips := page.search_for_white_strips(
                    clip=(0, b_table_header + 1, page.w, page.h)
            ):
                b_tables = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find any white strip below tables on {page_no_str}')

            # All side-by-side tables are separated by vertical white strips. Locate those strips
            page.set_rotation(90)
            if white_strips := page.search_for_white_strips(
                    clip=(page.h - b_tables, 0, page.h - b_table_header, page.w)
            ):
                table_separators = white_strips
            else:
                doc.close()
                raise ParsingError(f'Cannot find any vertical white strips between tables on '
                                   f'{page_no_str}')
            page.set_rotation(0)

            # Iterate over each table
            for l_table, r_table in zip(table_separators[:-1], table_separators[1:]):
                l_table += 1  # Some buffer so have a bit margins between tables  # noqa: PLW2901
                r_table += 1  # noqa: PLW2901
                table_clip_str = f'({l_table:.1f}, {b_table_header:.1f}, {r_table:.1f}, ' \
                                 f'{b_tables:.1f})'

                # Find table bottom
                if white_strips := page.search_for_white_strips(
                        clip=(l_table, b_table_header, r_table, b_tables + 10)
                ):
                    b_table = white_strips[0] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Cannot not find any white strip below the table '
                                       f'{table_clip_str} on {page_no_str}')

                # Get cols.
                cols = self._detect_cols(
                    page,
                    clip=(l_table, t_table_header, r_table, b_table_header),
                    col_min_gap=2,  # Col. names are quite far from each other, so use a larger gap
                    min_black_line_length=0.6
                )
                if len(cols) != 3:  # noqa: PLR2004
                    raise ParsingError(f'Expected three cols. in the table {table_clip_str} on '
                                       f'{page_no_str}. Found: {cols}')
                if match := re.search(r'LAP (\d+)', cols[0].text):
                    lap_no = int(match.group(1))
                else:
                    doc.close()
                    raise ParsingError(f'Expected "LAP x" to be the zero-th col. of table '
                                       f'{table_clip_str} on {page_no_str}. Found: {cols[0]}')
                if (cols[1].text != 'GAP') or (cols[2].text != 'TIME'):
                    doc.close()
                    raise ParsingError(f'Expected "GAP" and "TIME" to be the first and second '
                                       f'col. of table {table_clip_str} on {page_no_str}. Found: '
                                       f'{cols[1:]}')
                line_height = np.mean([i.b - i.t for i in cols])
                vlines = [cols[0].l,
                          0.8 * cols[0].r + cols[1].l / 5,  # 20% point between "LAP" and "GAP"
                          cols[1].l / 4 + cols[1].r / 4 + cols[2].l / 2,  # Midpoint between "GAP"
                          r_table]                                        # and "TIME", minus 1/4
                                                                          # width of "GAP"
                # Get row positions by white/grey background colours
                hlines = page.search_for_grey_white_rows(
                    clip=(l_table, b_table_header, r_table, b_table),
                    min_height=line_height / 3
                )

                # Parse the table using the grid above
                df = page.parse_table_by_grid(vlines=vlines, hlines=hlines, header_included=False)
                df.columns = [i.text.split()[0].lower() for i in cols]  # "LAP 5" --> "lap"
                df = df.rename(columns={'lap': 'car_no'})
                df = df.map(self._normalise_textblock)
                df['lap'] = lap_no

                # The row order/index is meaningful: it's the order/positions of the cars
                # Need extra care for lapped cars (harningle/fia-doc#19)
                # TODO: is this true for all cases? E.g. retirements?
                df = df.reset_index(drop=False, names=['position'])
                df['position'] += 1  # 1-indexed
                dfs.append(df)

        df = pd.concat(dfs, ignore_index=True)
        del dfs
        df.car_no = df.car_no.astype(int)

        # Extra cleaning for lapped cars
        """
        There is one tricky place: when a car is lapped (GAP col. is "1 LAP" or more), the actual
        lap number for the lapped car should be the lap number in PDF minus the #. of laps being
        lapped. That is, when the leader starts lap 10 (the table header is lap 10), the lapped car
        starts his lap 9 if GAP is "1 LAP".

        The lapping itself is easy to fix, but when a lapped car is in pit stop, the PDF shows
        "PIT" in the GAP col., so we cannot distinguish between a normal car in pit versus a lapped
        car in pit, and as a result we cannot fix the lap number for the lapped car. After applying
        the above fix, we will get duplicated lap numbers for a lapped car if it pits after being
        lapped. We shift the lap number for the lapped car by 1 to get the correct lap number. See
        the below example: we have lap number 30, 31, 33, 33 and it should be 30, 31, 32, 33. We
        shift the first "33" to "32" to fix it.

        in PDF              before fix      after fix "1 LAP"   after fix "PIT"

        LAP 31              lap time        lap time            lap time
        1 LAP   1:39.757    31  1:39.757    30  1:39.757        30  1:39.757
                                            ↑↑

        LAP 32
        1 LAP   1:39.748    32  1:39.748    31  1:39.748        31  1:39.748
                                            ↑↑

        LAP 33
        PIT     1:44.296    33  1:44.296    33  1:44.296        32  1:44.296
                                                                ↑↑

        LAP 34
        PIT     2:18.694    34  2:18.694    33  2:18.694        33  2:18.694
                                            ↑↑

        TODO: is this really mathematically correct? Can a lapped car pits and then gets unlapped?
        """
        df.lap = df.lap - df.gap.apply(
            lambda x: int(re.findall(r'\d+', x)[0]) if pd.notna(x) and ('LAP' in x) else 0
        )
        df = df.reset_index(drop=False).sort_values(by=['car_no', 'lap', 'index'])
        df.loc[(df.car_no == df.car_no.shift(-1)) & (df.lap == df.lap.shift(-1)), 'lap'] -= 1
        df.loc[(df.car_no == df.car_no.shift(1)) & (df.lap == df.lap.shift(1) + 2), 'lap'] -= 1
        del df['index']

        # TODO: Perez "retired and rejoined" in 2023 Japanese... Maybe just mechanically assign lap
        #       No. as 1, 2, 3, ... for each driver?
        return df

    def _parse_lap_chart(self) -> pd.DataFrame:
        doc = pymupdf.open(self.lap_chart_file)
        dfs = []
        starting_grid_dfs = []
        page: Page
        for page in doc:
            page = Page(page, file=self.lap_chart_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'

            # Table header/col. names are below "Race Lap Chart"
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            if lap_chart := page.search_for('Lap Chart', clip=top_half, dpi=100):
                t_table_header = lap_chart[0].y1 + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find "Lap Chart" on p.{page_no_str}')

            # Table header is above a black line
            if black_lines := page.search_for_black_lines(
                    clip=(0, t_table_header, page.w, page.h),
                    min_length=((lap_chart[0].bbox[2] - lap_chart[0].bbox[0]) / 2) / page.w
            ):
                t_table_body = black_lines[0]
            else:
                raise ParsingError(f'Cannot find any black line below the table header '
                                   f'on {page_no_str}')

            # Table bottom is a white strip
            """
            A white strip of any height is fine. Because the table always has a black vertical line
            between col. 0 and col. 1, so there is no white strip at all in the table. Any white
            strip must indicate the end of the table.
            """
            if white_strips := page.search_for_white_strips(clip=(0, t_table_body, page.w, page.h),
                                                            height=1):
                b_table = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Cannot find any white strip below the table on {page_no_str}')

            # Get cols.
            cols = self._detect_cols(page,
                                     clip=(0, t_table_header, page.w, t_table_body - 1),
                                     col_min_gap=3,  # Col. names are quite far from each other
                                     min_black_line_length=0.5)
            if len(cols) <= 1:
                doc.close()
                raise ParsingError(f'Expected at least two cols. on {page_no_str}. Found: {cols}')
            if cols[0].text != 'POS':
                doc.close()
                raise ParsingError(f'Expected "POS" to be the zero-th col. on {page_no_str}. '
                                   f'Found: {cols[0]}')
            for i in range(1, len(cols)):
                if not re.match(r'^\d+$', cols[i].text):
                    doc.close()
                    raise ParsingError(f'Expected the {i}-th col. to be a number on '
                                       f'{page_no_str}. Found: {cols[i]}')

            # Find a black vertical line below the black horizontal line above. This separates the
            # zero-th col. and the first col.
            """
            `Page.search_for_black_lines` is for horizontal lines only. So to search for vertical
            lines, we rotate the page, i.e. applying [[0, -1], [1, 0]].
            """
            page.set_rotation(270)
            black_lines = page.search_for_black_lines(clip=(t_table_body, 0, b_table, page.w),
                                                      min_length=0.7)
            black_lines = [page.w - i for i in black_lines]  # Transpose back
            page.set_rotation(0)
            if len(black_lines) != 1:
                raise ParsingError(f'Cannot find or find multiple vertical black lines below the '
                                   f'table header on {page_no_str}: {black_lines}')
            l_first_col = black_lines[0]
            vlines = [0,
                      l_first_col,
                      *[(cols[i].r + cols[i + 1].l) / 2 for i in range(1, len(cols) - 1)],
                      cols[-1].r + 1]

            # Locate rows by POS col.
            """
            There is no background colour to indicate the rows, so we brute force the row positions
            by looking at "POS" col., i.e. the positions of "GRID", "LAP 1", "LAP 2", etc. We can
            transpose the page and then use `._detect_cols` to get the positions. We don't care
            about the text, because the page is transposed, so of course the texts will be wrong,
            but the positions of the text are correct. We use a small `col_min_gap`, because after
            transpose, the char. width will become char. height, so the gap needs to be adjusted
            accordingly.
            """
            page.set_rotation(270)
            rows = self._detect_cols(
                page,
                clip=(t_table_body + 1, page.w - l_first_col - 1, b_table, page.w),
                col_min_gap=0.3,
                get_text=False
            )
            page.set_rotation(0)
            if not rows:
                doc.close()
                raise ParsingError(f'Cannot detect any rows in the zero-th col. on {page_no_str}')
            hlines = [t_table_body,
                      *[(rows[i].r + rows[i + 1].l) / 2 for i in range(len(rows) - 1)],
                      b_table]

            # Parse the table
            df = page.parse_table_by_grid(vlines=vlines,
                                          hlines=hlines,
                                          header_included=False,
                                          tol=3)
            df = df.map(self._normalise_textblock)

            # Reshape to long format, where a row is (lap, driver, position)
            df.columns = [i.text for i in cols]
            df.index.name = None
            if (df.POS == 'GRID').any():
                starting_grid_dfs.append(df[df.POS == 'GRID']
                                         .drop(columns='POS')
                                         .T
                                         .reset_index()
                                         .rename(columns={'index': 'starting_grid', 0: 'car_no'}))
                df = df[df.POS != 'GRID']
            df.POS = df.POS.str.removeprefix('LAP ').astype(int)
            df = (df.set_index('POS')
                  .stack()
                  .reset_index(name='car_no')
                  .rename(columns={'POS': 'lap', 'level_1': 'position'}))
            df = df[df.car_no.notna() & (df.car_no != '')]  # E.g., a car retires on lap 10, so lap
            df.position = df.position.astype(int)           # 11 will have a missing car No.
            df.car_no = df.car_no.astype(int)
            dfs.append(df)

        if not starting_grid_dfs:
            doc.close()
            raise ParsingError(f'Cannot find any starting grid row in {self.lap_chart_file}')

        starting_grid = pd.concat(starting_grid_dfs, ignore_index=True)
        starting_grid.car_no = starting_grid.car_no.astype(int)
        starting_grid.starting_grid = starting_grid.starting_grid.astype(int)
        self.starting_grid = starting_grid
        return pd.concat(dfs, ignore_index=True)

    def _parse_lap_analysis(self) -> pd.DataFrame:
        # TODO: this is identical to FP lap analysis and quali. lap times parser. Consider
        #       refactor/unify them
        doc = pymupdf.open(self.lap_analysis_file)
        dfs = []
        page: Page
        for page in doc:
            # Find "Lap Times"
            page = Page(page, file=self.lap_analysis_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'
            top_half = (page.w * 0.1, page.h * 0.1, page.w * 0.9, page.h / 2)
            lap_analysis = page.search_for('Lap Analysis', clip=top_half, dpi=100)
            if len(lap_analysis) != 1:
                doc.close()
                raise ParsingError(f'Find none or multiple "Lap Analysis" on {page_no_str}')
            b_lap_times = lap_analysis[0].y1
            # Will use height of "Lap Analysis" as a reference for the white strips between drivers
            lap_analysis_height = lap_analysis[0].bbox[3] - lap_analysis[0].bbox[1]

            # Find the white strip immediately below "Lap Times", below which are the tables
            if white_strips := page.search_for_white_strips(clip=(0, b_lap_times, page.w, page.h)):
                t_all_drivers = white_strips[0]
            else:
                doc.close()
                raise ParsingError(f'Expect at least a white strip below "Lap Analysis" on '
                                   f'{page_no_str}. Found: {white_strips}')

            # Find all black horizontal lines
            black_lines = page.search_for_black_lines(clip=(0, t_all_drivers, page.w, page.h),
                                                      min_length=0.125)
            if not black_lines:
                doc.close()
                raise ParsingError(f'Cannot find any black line below "Lap Analysis" on '
                                   f'{page_no_str}')

            # Exclude the bottommost black line, which is the footnote separator, not a table
            bottom_black_line: Optional[float] = None
            if long_black_lines := page.search_for_black_lines(
                    clip=(0, black_lines[0], page.w, page.h),
                    min_length=0.7
            ):
                black_lines = [l for l in black_lines
                               if not any(np.isclose(l, long_black_line, atol=5)
                                          for long_black_line in long_black_lines)]
                bottom_black_line = long_black_lines[0]
            if not black_lines:
                doc.close()
                raise ParsingError(f'Cannot find any black line below "Lap Analysis" on '
                                   f'{page_no_str}')

            # Find vertical white spaces separating the three side-by-side drivers
            """
            These white strips should be relatively tall. We use half of the "Lap Analysis" height
            as the threshold here. The search area also covers the black line below the table
            header (hence `+ 1` rather than `- 1` below). A driver may have a table w/ a header
            but no row, e.g. Leclerc in 2026 Italian race. The white space of the empty table
            body would otherwise merge with the gap between two drivers.
            """
            if len(black_lines) == 1:    # If only one row of drivers on the page, then the bottom
                b_page_content = page.h  # of the search area is page bottom, excl. footnote
                if bottom_black_line:
                    b_page_content = bottom_black_line - 1
                    if page_no_text := page.search_for(
                            f'Page {page.number + 1} of',
                            clip=(0, black_lines[-1], page.w, b_page_content)
                    ):
                        b_page_content = min(b_page_content, page_no_text[0].y0 - 1)
                clip = (page.h - b_page_content, 0, page.h - black_lines[0] + 1, page.w)
            else:
                clip = (page.h - black_lines[-1] + 1, 0, page.h - black_lines[0] + 1, page.w)
            page.set_rotation(90)
            driver_separators = page.search_for_white_strips(clip=clip,
                                                             height=lap_analysis_height * 0.5)
            page.set_rotation(0)
            # A driver has at least one table, so at least two white strips: one to the left of the
            # table and the other to the right of it
            if len(driver_separators) < 2:  # noqa: PLR2004
                doc.close()
                raise ParsingError(f'Expect at least two vertical white strips separating drivers '
                                   f'on {page_no_str}. Found: {driver_separators}')
            elif len(driver_separators) > 4:  # noqa: PLR2004
                doc.close()
                raise ParsingError(f'Expect at most four white strips separating drivers on '
                                   f'{page_no_str}. Found: {driver_separators}')

            # Each line should be the separator between a table header and its body, so use these
            # black lines to locate the tables
            for black_line in black_lines:
                # Table header is vertically between the first and second white strips above the
                # black line
                white_strips = page.search_for_white_strips(clip=(0, 0, page.w, black_line),
                                                            height=lap_analysis_height / 3)
                if len(white_strips) < 2:  # noqa: PLR2004
                    doc.close()
                    raise ParsingError(f'Found one or no white strip above the black line at '
                                       f'{black_line} on {page_no_str}: {white_strips}. Expected '
                                       f'at least two')
                t_driver = white_strips[-2] + 1
                t_table_header = white_strips[-1] + 1

                # Bottom of the table header is the very thin white strip above the black line
                if white_strip := page.search_for_white_strips(
                        clip=(0, t_table_header, page.w, black_line),
                        height=1
                ):
                    b_table_header = white_strip[-1] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any white strip separating table header '
                                       f'and body around {black_line} on {page_no_str}')

                # The shared bottom of all tables in the row is the white strip below black line
                if white_strips := page.search_for_white_strips(
                        clip=(0, black_line, page.w, page.h)
                ):
                    b_tables = white_strips[0] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any white strip below the black line at '
                                       f'{black_line} on {page_no_str}')

                # Parse each of the three side by side drivers' tables
                for l_driver, r_driver in zip(driver_separators[:-1], driver_separators[1:]):
                    l_driver += 1  # noqa: PLW2901
                    r_driver += 1  # noqa: PLW2901

                    # Get the driver name and car No.
                    driver = page.get_text(clip=(l_driver, t_driver, r_driver, t_table_header))
                    # Skip if no driver. E.g., four tables on a page. The second row only has one
                    # table, so should skip two in the second row
                    if (not driver) or (not ''.join(i.text for i in driver)):
                        continue
                    if match := re.match(r"^(\d+)\s+[A-Za-z'‘’ ]+$", driver[0].text):
                        car_no = int(match.group(1))
                    else:
                        doc.close()
                        raise ParsingError(f'Could not parse car No. in '
                                           f'({l_driver:.1f}, {t_driver:.1f}, {t_driver:.1f}, '
                                           f'{t_table_header:.1f}) on {page_no_str}: {driver}')

                    # Find the thin vertical white strip separating two tables of the driver
                    page.set_rotation(90)
                    table_separators = page.search_for_white_strips(
                        clip=(page.h - b_tables, l_driver, page.h - t_table_header, r_driver),
                        height=1
                    )
                    page.set_rotation(0)
                    if np.isclose(table_separators[0], l_driver, atol=5):   # Don't need driver
                        table_separators.pop(0)                             # separators here. Will
                    if np.isclose(table_separators[-1], r_driver, atol=5):  # add back manually
                        table_separators.pop(-1)                            # later
                    if table_separators:
                        table_separators.insert(0, l_driver)
                        table_separators.append(r_driver)
                    else:
                        table_separators = [l_driver, r_driver]

                    # Parse each of the two tables of the driver
                    for l_table, r_table in zip(table_separators[0:-1], table_separators[1:]):
                        # Refine table bottom
                        if white_strip := page.search_for_white_strips(
                                clip=(l_table, b_table_header + 1, r_table, b_tables + 10),
                                height=lap_analysis_height / 3
                        ):
                            b_table = white_strip[0] + 1
                        else:
                            doc.close()
                            raise ParsingError(
                                f'Cannot find any white strip below the table in ('
                                f'{l_table:.1f}, {b_table_header:.1f}, {r_table:.1f}, '
                                f'{b_tables:.1f}) on {page_no_str}'
                            )

                        # Get table header
                        cols = self._detect_cols(
                            page,
                            clip=(l_table, t_table_header, r_table, b_table_header),
                            col_min_gap=3,
                            min_black_line_length=0.5
                        )
                        if ((len(cols) != 2)  # noqa: PLR2004
                                or (cols[0].text != 'LAP')
                                or (cols[1].text != 'TIME')):
                            raise ParsingError(
                                f'Expected "LAP" and "TIME" cols. in ({l_table:.1f}, '
                                f'{t_table_header:.1f}, {r_table:.1f}, {b_table_header:.1f}) on '
                                f'{page_no_str}. Got: {cols}'
                            )
                        l_table = cols[0].l - 1  # More accurate left boundary  # noqa: PLW2901

                        # Vertical lines separating the two cols.
                        vlines = [l_table, cols[0].r, (cols[0].r + cols[1].l) / 2, r_table]

                        # Horizontal lines are located by the grey and white rows
                        hlines = page.search_for_grey_white_rows(
                            clip=(l_table, b_table_header + 1, r_table, b_table),
                            min_height=np.mean([i.b - i.t for i in cols]) / 2,
                            min_width=0.5
                        )

                        # Skip if no lap, e.g. Gasly DNS in 2024 Silverstone, so no lap for him
                        if not hlines:
                            warnings.warn(f'No lap found for {driver[0].text.replace("\n", ' ')}. '
                                          f'Please check if this is correct, e.g. DNS')
                            continue

                        # Parse the table
                        check_strikeout = EXPECTED_COLS['race_lap_times']['to_check_strikeout']
                        check_strikeout = [i + 1 for i, c in enumerate(cols)
                                           if c.text.lower() in check_strikeout]
                        df = page.parse_table_by_grid(vlines=vlines,
                                                      hlines=hlines,
                                                      header_included=False,
                                                      check_strikeout=check_strikeout or None)
                        df.columns = ['lap', 'pit', 'lap_time']
                        df['lap_time_deleted'] = df.lap_time.apply(lambda x: x.strikeout is True)
                        df = df.map(self._normalise_textblock)
                        df = df.dropna(subset='lap')  # E.g. Gasly 2024 Silverstone
                        if df.empty:
                            warnings.warn(f'No lap found for {driver[0].text.replace("\n", ' ')}. '
                                          f'Please check if this is correct, e.g. DNS')
                            continue
                        df['pit'] = (df.pit == 'P')
                        df['car_no'] = car_no
                        dfs.append(df)

        return pd.concat(dfs, ignore_index=True)

    def _parse_sector_analysis(self) -> pd.DataFrame:
        """Parse "Race Sector Analysis" PDF"""
        doc = pymupdf.open(self.sector_analysis_file)
        dfs = []
        page: Page
        for page in doc:
            # Find "Sector Analysis"
            page = Page(page, file=self.sector_analysis_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            sector_analysis = page.search_for('Sector Analysis', clip=top_half, dpi=100)
            if len(sector_analysis) != 1:
                doc.close()
                raise ParsingError(f'Find none or multiple "Sector Analysis" on {page_no_str}')
            b_sector_analysis = sector_analysis[0].y1
            sector_analysis_height = sector_analysis[0].bbox[3] - sector_analysis[0].bbox[1]

            """
            Layout is:

            Race Sector Analysis
            [white strip]
            driver No. [whitespace] driver name
            [white strip]
            SECTOR 1 [whitespace] SECTOR 2 [whitespace] SECTOR 3
            [white strip]
            LAP [whitespace] TIME [whitespace] KM/H [whitespace] TIME [whitespace] KM/H ...
            [black line]
            table content
            [white strip]
            potentially another table for another driver
            """

            # Find all white strips below "Sector Analysis"
            if not (white_strips := page.search_for_white_strips(
                    clip=(0, b_sector_analysis, page.w, page.h)
            )):
                doc.close()
                raise ParsingError(f'Expect at least a white strip below "Sector Analysis" on '
                                   f'{page_no_str}. Found: {white_strips}')

            # Between every two consecutive white strips, see if we can find a driver No. and name
            pat = re.compile(r"^(\d{1,2})\s+([A-Za-z'‘’ ]+)$")
            drivers: list[TextBlock] = []
            for i in range(len(white_strips) - 1):
                if car_no_driver := page.get_text(
                    'blocks',
                    clip=(0, white_strips[i] + 1, page.w / 3, white_strips[i + 1] + 1)
                ):  # `page.w / 3` assumes a driver's name won't occupy > 1/3 of the page width
                    # In case OCR breaks the text into multiple blocks
                    if len(car_no_driver) >= 2:  # noqa: PLR2004
                        driver_tb = TextBlock(text=' '.join(i.text for i in car_no_driver),
                                              bbox=(min(i.bbox[0] for i in car_no_driver),
                                                    min(i.bbox[1] for i in car_no_driver),
                                                    max(i.bbox[2] for i in car_no_driver),
                                                    max(i.bbox[3] for i in car_no_driver)))
                    else:
                        driver_tb = car_no_driver[0]
                    if pat.match(driver_tb.text.strip()):
                        drivers.append(driver_tb)

            # Parse the tables for each driver
            pat = re.compile(r'^SECTOR\s+1\s+SECTOR\s+2\s+SECTOR\s+3$')
            for driver_tb in drivers:
                car_no = int(driver_tb.text.split(maxsplit=1)[0])

                # Below each driver's name, should have "SECTOR 1 SECTOR 2 SECTOR 3", unless he has
                # no lap at all (e.g. DNS or crash before sector 1 finishes)
                white_strips = page.search_for_white_strips(
                    clip=(0, driver_tb.y1 + 1, page.w, page.h),
                    height=sector_analysis_height / 3
                )
                if len(white_strips) < 2:  # noqa: PLR2004
                    raise ParsingError(f'Expected at least two white strips below the driver '
                                       f'"{driver_tb.text}" on {page_no_str}. Found: '
                                       f'{white_strips}')
                sector_tbs = page.get_text(
                    'blocks',
                    clip=(0, white_strips[0] + 1, page.w * 0.5, white_strips[1] + 1)
                )
                if len(sector_tbs) >= 2:  # noqa: PLR2004
                    sector_tb = TextBlock(text=' '.join(i.text for i in sector_tbs),
                                          bbox=(min(i.bbox[0] for i in sector_tbs),
                                                min(i.bbox[1] for i in sector_tbs),
                                                max(i.bbox[2] for i in sector_tbs),
                                                max(i.bbox[3] for i in sector_tbs)))
                elif len(sector_tbs) == 1:
                    sector_tb = sector_tbs[0]
                # Find nothing. Can be a DNS driver at the bottom of the page
                else:
                    warnings.warn(f'Found no "SECTOR 1 SECTOR 2 SECTOR 3" text below driver '
                                  f'"{driver_tb.text}" on {page_no_str}. Skipping him. Please '
                                  f'check if this is expected, e.g. DNS')
                    continue
                # Find something else. Can be a DNS driver and we find the next driver's text
                if not pat.match(sector_tb.text.strip()):
                    warnings.warn(f'Expected "SECTOR 1 SECTOR 2 SECTOR 3" text below driver '
                                  f'{driver_tb.text} on {page_no_str}. Found: {sector_tb.text}. '
                                  f'Skipping him. Please check if this is expected, e.g. DNS')
                    continue

                # Find the horizontal black line below "SECTOR 1 SECTOR 2 SECTOR 3", which
                # separates the table's header and content
                if black_lines := page.search_for_black_lines(
                    clip=(0, sector_tb.y1 + 1, page.w, page.h),
                    min_length=0.4
                ):
                    b_table_header = black_lines[0]
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any black line below "SECTOR 1 SECTOR 2 '
                                       f'SECTOR 3" for driver {driver_tb.text} on {page_no_str}')

                # Find the next white strip below the black line, which is the end of the table
                if white_strips := page.search_for_white_strips(
                    clip=(0, b_table_header + 1, page.w, page.h)
                ):
                    b_tables = white_strips[0] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any white strip below the table for driver '
                                       f'{driver_tb.text} on {page_no_str}')

                # Find the two side-by-side tables for the driver, which are separated by a
                # vertical white strip. The search area also covers the black line below the table
                # header (hence `+ 1` for `clip` bottom below). Otherwise, if a table has a single
                # white row, e.g. Leclerc's "INCOMPLETE" lap in 2026 Italian race, the gaps between
                # its cells would be mistaken for the gap between two tables
                page.set_rotation(90)
                table_separators = page.search_for_white_strips(
                    clip=(
                        page.h - b_tables,
                        driver_tb.x0 - 1,
                        page.h - b_table_header + 1,
                        page.w
                    ),
                    height=sector_analysis_height / 3
                )
                page.set_rotation(0)
                if len(table_separators) >= 3:  # noqa: PLR2004
                    doc.close()
                    raise ParsingError(f'Expected one or two tables for driver {driver_tb.text} '
                                       f'on {page_no_str}. Found more than two vertical white '
                                       f'strips separating the tables: {table_separators}')
                table_separators.insert(0, driver_tb.x0 - 1)

                # Parse each table for the driver
                for l_table, r_table in zip(table_separators[:-1], table_separators[1:]):
                    # Refine table bottom
                    if white_strips := page.search_for_white_strips(
                            clip=(l_table, b_table_header + 1, r_table, b_tables + 10),
                            height=sector_analysis_height / 3
                    ):
                        b_table = white_strips[0] + 1
                    else:
                        doc.close()
                        raise ParsingError(
                            f'Cannot find any white strip below the table in ('
                            f'{l_table:.1f}, {b_table_header:.1f}, {r_table:.1f}, '
                            f'{b_tables:.1f}) on {page_no_str}'
                        )

                    # Cols.
                    cols = self._detect_cols(
                        page,
                        clip=(l_table, sector_tb.y1 + 1, r_table, b_table_header - 1),
                        col_min_gap=2
                    )
                    if [i.text.lower() for i in cols] \
                            != EXPECTED_COLS['race_sector_analysis']['required']:
                        doc.close()
                        raise ParsingError(
                            f'Expected cols. {EXPECTED_COLS["race_sector_analysis"]['required']} '
                            f'in ({l_table:.1f}, {sector_tb.y1:.1f}, {r_table:.1f}, '
                            f'{b_table_header:.1f}) on {page_no_str}. Found: {cols}'
                        )
                    vlines = [l_table,
                              (cols[0].r + cols[1].l) / 2,
                              (cols[1].r + cols[2].l) / 2,
                              (cols[2].r + cols[3].l) / 2,
                              (cols[3].r + cols[4].l) / 2,
                              (cols[4].r + cols[5].l) / 2,
                              (cols[5].r + cols[6].l) / 2,  # Leave enough width for "TIME" col.,
                              cols[6].r + 1,                # in case it is "INCOMPLETE"
                              r_table]

                    # Rows are coloured in white and grey alternately
                    hlines = page.search_for_grey_white_rows(
                        clip=(l_table, b_table_header + 1, r_table, b_table + 1),
                        min_height=np.mean([i.b - i.t for i in cols]) / 2,
                        min_width=0.5
                    )
                    if not hlines:
                        warnings.warn(f'No lap found for {driver_tb.text} on {page_no_str}. '
                                      f'Please check if this is expected, e.g. DNS')
                        continue

                    # Parse the table
                    # TODO: probably shouldn't hardcode the indices
                    check_strikeout = [len(cols) - 1]
                    to_parse = [0, len(cols) - 1]
                    df = page.parse_table_by_grid(vlines=vlines,
                                                  hlines=hlines,
                                                  header_included=False,
                                                  allow_multiple_texts_per_cell=[0],
                                                  parse_cols=to_parse,
                                                  check_strikeout=check_strikeout)
                    df.columns = ['lap', 'sector_1_time', 'sector_1_speed', 'sector_2_time',
                                  'sector_2_speed', 'sector_3_time', 'sector_3_speed', 'lap_time']
                    df['car_no'] = car_no
                    df['lap_time_deleted'] = df.lap_time.apply(lambda x: x.strikeout is True)
                    df = df.map(self._normalise_textblock)
                    dfs.append(df)

        # Clean up
        df = pd.concat(dfs, ignore_index=True)
        df['pit'] = df.lap.str.contains('P', regex=False)
        df = df[df.lap_time != 'INCOMPLETE']                            # TODO: check if correct
        df.lap = (df.lap.astype(str)
                  .str.rstrip(' P')
                  .str.removesuffix('.0')
                  .astype(int))  # TODO: check if correct
        return df

    def _parse_lap_times(self) -> pd.DataFrame:
        # Get lap times from Race Lap Analysis PDF or Race Sector Analysis PDF
        if self.lap_analysis_file:
            df = self._parse_lap_analysis()
        elif self.sector_analysis_file:
            df = self._parse_sector_analysis()
        else:
            raise FileNotFoundError('Neither lap analysis PDF nor sector analysis PDF is '
                                    'provided. Cannot get lap times')

        # Lap 1's lap times are calendar time in Race Lap Analysis. To get the actual lap time for
        # lap 1, we parse Race History Chart PDF
        if self.history_chart_file:
            lap_1 = (self._parse_history_chart()[['car_no', 'lap', 'time']]
                     .sort_values(by=['car_no', 'lap'])
                     .groupby('car_no')
                     .first()  # See #60
                     .assign(lap=1)
                     .reset_index())
            df = df.merge(lap_1, on=['car_no', 'lap'], how='outer', indicator=True, validate='1:1')
            assert (df[df.lap == 1]['_merge'] == 'both').all(), (
                f'Some cars on lap 1 only appear in one of {self.lap_analysis_file} and '
                f'{self.history_chart_file}'
            )
            df.loc[df.lap == 1, 'lap_time'] = df.loc[df.lap == 1, 'time']
            del df['time'], df['_merge'], lap_1
        else:
            warnings.warn("Lap 1' lap times are missing because history chart PDF is not "
                          "available")
            df = df[df.lap != 1]

        # Merge in car positions from Race Lap Chart PDF
        if self.lap_chart_file:
            df = df.merge(self._parse_lap_chart(), on=['car_no', 'lap'], how='outer',
                          indicator=True, validate='1:1')
            assert (df._merge == 'both').all(), (
                f'Some laps only found in only one of {self.lap_analysis_file} and '
                f'{self.lap_chart_file}'
            )
            del df['_merge']
        else:
            warnings.warn('Positions are missing because lap chart PDF is not available')
            df['position'] = None

        # Merge in the fastest lap info. from final classification
        # TODO: drivers DNS or DNF before end of lap 1 have no lap at all, so drop them. Check
        temp = self.classification_df[['car_no', 'fastest_lap_time', 'fastest_lap_no',
                                       'laps_completed']]
        temp = temp[temp.laps_completed >= 1]
        df = df.merge(temp, on='car_no', how='outer', indicator=True, validate='m:1')
        # TODO: I really want the below check but it fails to handle one case: a driver drives
        #       normally but get DSQ after several laps. He will have lap data in the lap analysis
        #       PDF but in classification PDF, he is DSQ so has zero lap completed. In such case,
        #       we will have more drivers in the lap analysis PDF than in the classification PDF,
        #       and the below check will fail
        # assert (df._merge == 'both').all(), \
        #     f'Some drivers only found in only one of {self.lap_analysis_file} and ' \
        #     f'{self.classification_file}: {df[df._merge != "both"].car_no.unique()}'
        del df['_merge']
        temp = df[df.lap == df.fastest_lap_no]
        if (temp.lap_time != temp.fastest_lap_time).any():
            diff = temp[temp.lap_time != temp.fastest_lap_time]
            raise AssertionError(f'fastest lap time in lap times PDF does not match the one in '
                                 f'classification PDF\n: {diff.to_string(index=False)}')
        df['is_fastest_lap'] = (df.lap == df.fastest_lap_no)
        del df['fastest_lap_time'], df['fastest_lap_no']

        def to_json() -> list[dict]:
            temp = df.copy()
            temp.lap = temp.apply(
                lambda x: LapObject(
                    number=x.lap,
                    position=x.position,
                    time=duration_to_millisecond(x.lap_time),
                    is_entry_fastest_lap=x.is_fastest_lap
                ),
                axis=1
            )
            temp = temp.groupby('car_no')[['lap']].agg(list).reset_index()
            temp['session_entry'] = temp.car_no.map(
                lambda x: SessionEntryForeignKeys(
                    year=self.year,
                    round=self.round_no,
                    session='R' if self.session == 'race' else 'SR',
                    car_number=x
                )
            )
            return temp.apply(
                lambda x: LapImport(
                    object_type="Lap",
                    foreign_keys=x.session_entry,
                    objects=x.lap
                ).model_dump(exclude_unset=True),
                axis=1
            ).tolist()

        df.to_json = to_json
        return df

    def _cross_validate(self) -> None:
        """Cross validate against other PDFs or fastf1?"""
        raise NotImplementedError


class QualifyingParser(BaseParser):
    # TODO: need better docstring
    # TODO: probably need to refactor this. Not clean
    def __init__(
            self,
            classification_file: str | os.PathLike,
            lap_times_file: Optional[str | os.PathLike],
            sector_analysis_file: Optional[str | os.PathLike],
            year: int,
            round_no: int,
            session: QualiSessionT
    ):
        self.classification_file = classification_file
        if lap_times_file:
            warnings.warn('Lap times PDF will be ignored', DeprecationWarning)
        self.lap_times_file = None  # Deprecated. Keep for API backward compatibility
        self.sector_analysis_file = sector_analysis_file
        self.session = session
        self.year = year
        self.round_no = round_no
        self._check_session()
        # self._cross_validate()

    @cached_property
    def classification_df(self) -> pd.DataFrame:
        return self._parse_classification()

    @cached_property
    def lap_times_df(self) -> pd.DataFrame:
        def to_json(df: pd.DataFrame) -> list[dict]:
            # Drop laps that should be dropped
            df = df[
                # Skip if lap 1 is a calendar time lap
                ~((df.lap_no == 1) & df.lap_time.str.match(re.compile(r'^\d{2}:\d{2}:\d{2}$')))
                # Keep all others, incl. laps w/o lap No. (from `._apply_fallback_fastest_laps`)
                & ((df.lap_no >= 1) | (df.lap_no.isna()))
                # Drop INCOMPLETE laps
                & (df.lap_time != 'INCOMPLETE')
            ]

            # Warning laps w/ calendar time as lap time and drop them (shouldn't have such lap
            # but the raw PDF is shit...)
            calendar_time_laps = df.lap_time.str.match(re.compile(r'^\d{2}:\d{2}:\d{2}$'))
            temp = df[calendar_time_laps]
            if not temp.empty:
                warnings.warn(f'Found calendar time as lap time after lap 1 for drivers:\n'
                              f'{temp[["lap_no", "car_no", "lap_time"]].to_string(index=False)}')
            df = df[~calendar_time_laps]

            lap_data = []
            df.lap_time = df.lap_time.apply(duration_to_millisecond)
            for q in [1, 2, 3]:
                temp = df[df.Q == q].copy()
                temp['lap'] = temp.apply(
                    lambda x: LapObject(
                        number=x.lap_no,
                        time=x.lap_time,
                        is_deleted=x.lap_time_deleted,
                        is_entry_fastest_lap=x.is_fastest_lap
                    ),
                    axis=1
                )
                temp = temp.groupby('car_no')[['lap']].agg(list).reset_index()
                temp['session_entry'] = temp['car_no'].map(
                    lambda x: SessionEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        session=f'Q{q}' if self.session == 'quali' else f'SQ{q}',
                        car_number=x
                    )
                )
                temp['lap_data'] = temp.apply(
                    lambda x: LapImport(
                        object_type='Lap',
                        foreign_keys=x['session_entry'],
                        objects=x['lap']
                    ).model_dump(exclude_unset=True),
                    axis=1
                )
                lap_data.extend(temp['lap_data'].tolist())
            return lap_data

        def _assign_session_to_lap(classification: pd.DataFrame, df: pd.DataFrame) \
                -> pd.DataFrame:
            """
            Assign quali. session to laps and generate a column to indicate if a lap is the fastest
            lap in this session

            TODO: probably need to refactor this later... To tedious now

            :param classification: `self.classification_df`
            :param df: `self._sanitise_sector_analysis_df(self._parse_sector_analysis())`
            :return: A df. with "Q" col. for quali. session, and a "is_fastest_lap" column to flag
                     the fastest lap in each session for each driver
            """
            # Assign session to lap No., e.g. lap 8 is in Q2, lap 15 is in Q3, etc., based on the
            # total #. of laps in each session from the classification PDF
            classification = classification.copy()
            classification.Q1_LAPS = classification.Q1_LAPS.astype(float)
            classification.Q2_LAPS = classification.Q2_LAPS.astype(float) + classification.Q1_LAPS
            df = df.merge(classification[['NO', 'Q1_LAPS', 'Q2_LAPS']],
                          left_on='car_no', right_on='NO', how='left')
            # TODO: should check if all merged. There shouldn't be any left only cars. Can have
            #       some right only cars, e.g. DNS, so all right only cars should be NOT CLASSIFIED
            #       drivers

            del df['NO']
            df['Q'] = 1
            df.loc[df.lap_no > df.Q1_LAPS, 'Q'] = 2
            df.loc[df.lap_no > df.Q2_LAPS, 'Q'] = 3

            # The final lap in each session should be a pit lap, or an INCOMPLETE lap
            for q in [1, 2, 3]:
                check = df[df.Q == q].groupby('car_no', as_index=False)[['incomplete', 'pit']] \
                    .last()
                check = check[(check.pit != True) & ~check.incomplete]  # noqa: E712
                if not check.empty:
                    raise ValidationError(f'Found drivers ending Q{q} not with a pit lap or an '
                                          f'INCOMPLETE lap:\n{check.to_string(index=False)}')

            # TODO: the lap immediately before the first Q2 and Q3 lap, i.e. the last lap in each
            #       session, should be a pit lap. Or is it? Crashed? Red flag?
            del df['Q1_LAPS'], df['Q2_LAPS']

            """
            A lap time can be deleted by a post-session penalty (e.g. track limits) that is
            recorded only in classification PDF's "PENALTIES" table, not struck through in sector
            analysis PDF. E.g. 2026 Miami SQ1 Albon's 1:30.988 was deleted, so his (valid) fastest
            lap is 1:31.322, not the (faster on paper) 1:30.988 in sector analysis PDF. If a
            penalty names a car No. and contains its lap time, we delete that lap: flag it as
            `is_deleted = True`.
            """
            for penalty in self._parse_penalties(self.classification_file):
                deleted = df.apply(
                    lambda r, p=penalty: bool(re.search(rf'\bCar {r.car_no}\b', p))
                                         and (str(r.lap_time).replace(':', '.') in p
                                              or (str(r.lap_time) in p)),
                    axis=1
                )
                df.loc[deleted, 'lap_time_deleted'] = True

            # Flag which lap is the fastest lap
            def _try_duration_to_millisecond(s: str) -> float:
                try:
                    return duration_to_millisecond(s)['milliseconds']
                except:  # noqa: E722
                    return np.inf
            df['lap_time_ms'] = df.lap_time.apply(_try_duration_to_millisecond)
            fastest_lap = (df[(df.lap_time_deleted == False)  # noqa: E712
                              & ~np.isinf(df.lap_time_ms)
                              & ~df.incomplete]
                           .groupby(['car_no', 'Q'], as_index=False).
                           lap_time_ms
                           .min())

            # Generate fastest lap flag
            df = df.merge(fastest_lap, on=['car_no', 'Q'], validate='m:1', how='left',
                          suffixes=('', '_fastest'))
            """
            A driver can set the exact same lap time multiple times in a session (e.g. 2025
            Canadian Q1 Stroll had 1:12.517 on lap 4 and 11). The tie-breaking rule is to pick the
            earliest fastest lap as the fastest, same as FIA rules.
            """
            df['is_fastest_lap'] = False
            tied = ((df.lap_time_ms == df.lap_time_ms_fastest) & (df.lap_time_deleted == False))  # noqa: E712
            first = df[tied].sort_values('lap_no').groupby(['car_no', 'Q']).head(1).index
            df.loc[first, 'is_fastest_lap'] = True
            del df['lap_time_ms'], df['lap_time_ms_fastest']

            """
            A driver who set no valid time in a session (classification PDF shows "DNS"/"DNF"/"DSQ"
            for him, or is blank) has no official fastest lap. In such case, even if he completed
            several laps, such as an out lap then a pit lap, we label all laps as
            `is_fastest_lap = False`. E.g. 2025 Monaco Q2 Russell did an out lap in Q2 then engine
            problem and DNS on his flying lap. His out lap will have `is_fastest_lap = False`, even
            though it's his only (and thus mathematically fastest) lap.

            This also handles post-session DSQ issues. E.g., 2026 Miami sprint quali. Albon's
            fastest lap in SQ1 was deleted AFTER he already made some laps in SQ2. Classification
            PDF is blank for his SQ2, and here we would correctly mark all his laps as
            `is_fastest_lap = False`.

            In addition, DSQ drivers shouldn't have fastest lap in any session. He may appear as
            "DQ" in the normal classification table with fastest lap time being non-missing (e.g.
            2024 Monaco quali.), or in a separate "DISQUALIFIED" table w/o fastest lap time (e.g.
            2025 Azerbaijan quali.) Anyways, we keep all laps, but none of them would get
            `is_fastest_lap = True`.
            """
            dsq_drivers = classification[classification.finishing_status == 20].NO  # noqa: PLR2004
            no_time = (classification[['NO', 'Q1', 'Q2', 'Q3']]
                       .melt(id_vars='NO', var_name='Q', value_name='_v'))
            no_time = no_time[no_time._v.isin(['DNS', 'DNF', 'DSQ']) | no_time._v.isna()]
            no_time.Q = no_time.Q.str.lstrip('Q').astype(int)
            no_time_pairs = list(zip(no_time.NO, no_time.Q))
            df.loc[pd.MultiIndex.from_arrays([df.car_no, df.Q]).isin(no_time_pairs),
                   'is_fastest_lap'] = False
            df.loc[df.car_no.isin(dsq_drivers), 'is_fastest_lap'] = False

            """
            A driver can be present in the sector analysis PDF but entirely absent from the
            classification PDF, e.g. 2026 Australian Q1 Verstappen did an out lap then crashed on
            the following flying lap. Like DNS/DNF drivers, they have no official fastest lap, so
            label all their laps as `is_fastest_lap = False`.
            """
            missing_in_classification = df[~df.car_no.isin(classification.NO)].car_no.unique()
            if missing_in_classification.size > 0:
                warnings.warn(f'Found drivers {missing_in_classification} in sector analysis PDF '
                              f'but not in classification PDF. Assuming they are not classified, '
                              f'e.g. set no valid lap time')
            df.loc[~df.car_no.isin(classification.NO), 'is_fastest_lap'] = False
            fastest_lap = df[df.is_fastest_lap][['car_no', 'Q', 'lap_time']]

            # Cross-validate fastest lap time with classification PDF
            fl_classification = (classification[['NO', 'Q1', 'Q2', 'Q3']]
                                 .melt(id_vars='NO',
                                       var_name='Q',
                                       value_name='fl_time_classification')
                                 .dropna())
            fl_classification.Q = fl_classification.Q.str.lstrip('Q').astype(int)
            fl_classification = fl_classification[~fl_classification.fl_time_classification.isin(
                ['DNS', 'DNF', 'DSQ']
            )]
            # DSQ drivers have no fastest lap on either side: their laps are all unflagged above,
            # and their times in classification PDF, if any, don't count (#61, #90)
            fl_classification = fl_classification[~fl_classification.NO.isin(dsq_drivers)]
            fastest_lap = fastest_lap.merge(fl_classification,
                                            left_on=['car_no', 'Q'],
                                            right_on=['NO', 'Q'],
                                            validate='1:1',
                                            how='outer',
                                            indicator=True)
            temp = fastest_lap[fastest_lap._merge != 'both']
            if not temp.empty:
                raise ValidationError(f'Fastest laps in sector analysis PDF (left) are different '
                                      f'from classification PDF (right) for drivers:\n'
                                      f'{temp[["car_no", "Q", "_merge"]].to_string(index=False)}')
            del fastest_lap['NO'], fastest_lap['_merge']
            temp = fastest_lap[fastest_lap.lap_time != fastest_lap.fl_time_classification]
            if not temp.empty:
                raise ValidationError(f'Fastest lap times in sector analysis PDF are different '
                                      f'from classification PDF for drivers:\n'
                                      f'{temp.to_string(index=False)}')
            del fastest_lap['fl_time_classification']

            # Only one (or no) fastest lap in each session
            temp = df.groupby(['car_no', 'Q'], as_index=False).is_fastest_lap.sum()
            temp = temp[temp.is_fastest_lap >= 2]  # noqa: PLR2004
            if not temp.empty:
                raise ParsingError(f'Found multiple fastest laps within a session:\n'
                                   f'{temp.to_string(index=False)}')

            # Cross-validate fastest lap No. with classification PDF
            """
            Classification PDF identifies the fastest laps by calendar time, e.g. "18:17:46". In
            sector analysis PDF, each driver's first lap time is the calendar time, e.g.
            "18:05:42"; for the rest laps, the time is the lap time, e.g. "1:24.160". Therefore, we
            can simply cumsum the lap times to get the calendar time of each lap, e.g.

            18:05:42 + 1:24.160 = 18:07:06.160

            The tricky part is rounding. Sometimes we have 18:17:15.674 -> 18:17:16, but in other
            times it is 18:17:46.783 -> 18:17:46. It seems to be not rounding to floor, not to
            ceil, and not to the nearest... Therefore, we allow one second difference. For a given
            driver, it's impossible to have two different laps finishing within one calendar
            second, so one second error in calendar time is ok to identify a lap.

            However, in very rare cases, the calendar time in sector analysis PDF can be wrong...
            See #88.

            We can have multiple calendar time rows, e.g. 2026 Brazilian. These often happen when a
            driver returns to pit early, e.g. out lap and immediately into the pit, without even
            starting a flying lap. Need to collect all of them.
            """
            df['calendar_time'] = (df.lap_time
                                   .replace('INCOMPLETE', '0:00.000')
                                   .apply(time_to_timedelta))
            clock_group = (df.lap_time.str.fullmatch(r'\d{2}:\d{2}:\d{2}')
                           .groupby(df.car_no)
                           .cumsum())
            df.calendar_time = df.groupby([df.car_no, clock_group]).calendar_time.cumsum()
            df['is_fastest_lap_classification'] = False
            for q in [1, 2, 3]:
                temp = classification[['NO', f'Q{q}_TIME']].dropna(subset=f'Q{q}_TIME')
                temp['calendar_time'] = temp[f'Q{q}_TIME'].apply(time_to_timedelta)
                temp = temp.rename(columns={'NO': 'car_no'}).sort_values('calendar_time')
                df = df.sort_values('calendar_time')
                df = pd.merge_asof(df,
                                   temp,
                                   on='calendar_time',
                                   by='car_no',
                                   direction='nearest',
                                   tolerance=pd.Timedelta(seconds=5))

                # Check if all drivers in the final classification are merged
                """
                But not vice versa. E.g., a DSQ driver can have many laps in sector analysis PDF,
                but has nothing in classification PDF, e.g. Ocon in 2025 Azerbaijan quali. So we
                allow for sector analysis-only drivers. However, there shouldn't by any
                classification-only drivers.
                """
                temp = classification[['NO', f'Q{q}_TIME']].dropna(subset=f'Q{q}_TIME').merge(
                    df[df.Q == q][['car_no']].drop_duplicates(),
                    left_on='NO',
                    right_on='car_no',
                    how='outer',
                    indicator=True
                )
                classification_only = temp[temp._merge == 'left_only']
                assert classification_only.empty, \
                    f"Some drivers' fastest laps in Q{q} cannot be found in sector analysis " \
                    f"PDF: {classification_only.NO.to_list()}"
                sector_analysis_only = temp[temp._merge == 'right_only']
                if not sector_analysis_only.empty:
                    warnings.warn(f'Found drivers in Q{q} in sector analysis PDF but not in '
                                  f'classification PDF: {sector_analysis_only.car_no.to_list()}. '
                                  f'Assuming they are DSQ-ed or DNF or DNS')
                df.loc[df[f'Q{q}_TIME'].notna(), 'is_fastest_lap_classification'] = True
                del df[f'Q{q}_TIME']
            df.loc[df.lap_time == 'INCOMPLETE', 'is_fastest_lap_classification'] = False

            # DSQ drivers shouldn't get any fastest lap, even if classification PDF (sometimes)
            # still gives fastest lap time to them (#90)
            df.loc[df.car_no.isin(dsq_drivers), 'is_fastest_lap_classification'] = False
            temp = df[df.is_fastest_lap != df.is_fastest_lap_classification]
            if not temp.empty:
                temp = temp[['lap_no', 'car_no', 'Q', 'lap_time', 'calendar_time',
                             'is_fastest_lap', 'is_fastest_lap_classification']]
                warnings.warn(f'Fastest lap numbering/calendar time in sector analysis PDF is '
                              f'different from that in classification PDF. Will proceed with the '
                              f'numbering in sector analysis PDF:\n{temp.to_string(index=False)}')
            del df['is_fastest_lap_classification']
            return df

        # If no sector analysis PDF available, then return the fastest laps only
        if not self.sector_analysis_file:
            warnings.warn('Sector analysis PDF is not provided. Can get fastest laps only from '
                          'classification PDF. No per-lap data available')
            df = self._apply_fallback_fastest_laps(pd.DataFrame(columns=['car_no'], data=[]),
                                                   self.classification_df.NO.unique())
            df.to_json = partial(to_json, df)
            return df

        # If sector analysis PDF is available
        df = self._sanitise_sector_analysis_df(self._parse_sector_analysis())
        df = _assign_session_to_lap(self.classification_df, df)
        df.to_json = partial(to_json, df)  # TODO: Very bad
        return df

    def _check_session(self) -> None:
        """Check that the input session is valid. Raise an error otherwise"""
        if self.session not in get_args(QualiSessionT):
            raise ValueError(f'Invalid session: {self.session}. '
                             f'Valid sessions are: {get_args(QualiSessionT)}"')
        return

    def _parse_classification(self):
        # Find the page with "Qualifying Session Final Classification"
        doc = pymupdf.open(self.classification_file)
        classification = []
        page: Page
        for i in range(len(doc)):
            page = Page(doc[i], file=self.classification_file)  # noqa: PLW2901
            # Table/page title should appear in top half of the page
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            if '.pdf' in page.get_text()[0].text:  # Fix #59
                continue
            classification = page.search_for('Final Classification', clip=top_half, dpi=100)
            if classification:
                break
            classification = page.search_for('Provisional Classification', clip=top_half, dpi=100)
            if classification:
                warnings.warn('Found and using provisional classification, not the final one')
                break
        if not classification:
            doc.close()  # TODO: check docs. Do we need to manually close it? Memory safe?
            raise ParsingError(f'"Final Classification" or "Provisional Classification" not found '
                               f'on any page in {self.classification_file}')

        # Bottom of "Final Classification"
        page_no_str = f'p.{page.number} in {self.classification_file}'
        b_classification = classification[0].y1 + 1

        # First black horizontal line below "Classification" separates table header and table body
        if black_lines := page.search_for_black_lines(clip=(0, b_classification, page.w, page.h)):
            t_table_body = black_lines[0]
        else:
            doc.close()
            raise ParsingError(f'Cannot find the black line separating table header and table '
                               f'body below "Final Classification" on {page_no_str}')

        # Get cols.
        cols = self._detect_cols(page,
                                 clip=(0, b_classification + 1, page.w, t_table_body - 1),
                                 col_min_gap=1)
        if not cols:
            doc.close()
            raise ParsingError(f'Cannot locate col. names in the table header on {page_no_str}')
        if self.session == 'sprint_quali':  # Always use "Q1", "Q2", and "Q3" for both quali. and
            for col in cols:           # sprint quali.
                if col.text == 'SQ1':
                    col.text = 'Q1'
                elif col.text == 'SQ2':
                    col.text = 'Q2'
                elif col.text == 'SQ3':
                    col.text = 'Q3'
        for col_name in ['LAPS', 'TIME']:  # Add prefix to "LAPS" and "TIME" for each session
            session = 1
            for col in cols:
                if col.text == col_name:
                    col.text = f'Q{session}_{col.text}'
                    session += 1
        col_name_to_tb = {i.text: i for i in cols}  # Col. name --> its TextBlock
        col_row_height = np.mean([i.bbox[3] - i.bbox[1] for i in cols])

        # Check required cols. are present
        req_cols = EXPECTED_COLS['quali_classification']['required']
        detected_cols = {name.lower() for name in col_name_to_tb}
        if not req_cols.issubset(detected_cols):
            doc.close()
            raise ParsingError(f'Missing required cols. {req_cols} in {self.classification_file}. '
                               f'Got: {detected_cols}')

        # The table ends with a white strip below the table header
        if white_strips:= page.search_for_white_strips(clip=(0, t_table_body, page.w, page.h),
                                                       height=col_row_height / 3):
            b_table = white_strips[0]
        else:
            doc.close()
            raise ParsingError(f'Cannot find table bottom by white strip on {page_no_str}')

        # Get col. vertical positions
        """
        All cols. can easily be located by the left or right boundary of the col. name, except for
        the boundary between ENTRANT and Q1, Q1 % and Q1_TIME, Q1_TIME and Q2, and Q2_TIME and Q3.
        We cannot handle them using `._detect_cols` with the entire table area, because the gaps
        between cols. are tiny (NAT and ENTRANT are very close), so we need to use small
        `col_min_gap`. However, a small `col_min_gap` will split some cols. into two (e.g.,
        1:23.456 into 1: and 23.456). Therefore, we handle these three boundaries separately.

        ENTRANT and Q1:
        We look at the table body area between the left of ENTRANT and the left of Q1_LAPS. This
        area should contain the ENTRANT col. and the Q1 col. only. Between them is some sizable
        gap. We can use the gap as the boundary between the two cols.

        Q1 % and Q1_TIME:
        We don't always have the Q1 % col. (the "%" as in the 107% rule). E.g., 2024 Chinese has
        this col., but 2024 Las Vegas does not. If we do have it in `col_names`, then do it.
        Otherwise all good.

        Q1_TIME and Q2, and Q2_TIME and Q3:
        There is a vertical thin line between them. The line is super thin so we need to use higher
        DPI (bigger `scaling_factor`) to detect it.
        """
        # Boundary between ENTRANT and Q1
        cols = self._detect_cols(page,
                                 clip=(col_name_to_tb['ENTRANT'].l - 1,
                                       t_table_body + 1,
                                       col_name_to_tb['Q1_LAPS'].l,
                                       b_table + 1),
                                 col_min_gap=1)
        if not (len(cols) == 2 and re.match(r'[\d:\n.]+', cols[1].text)):  # noqa: PLR2004
            doc.close()
            raise ParsingError(f'Cannot locate the boundary between ENTRANT and Q1 on '
                               f'{page_no_str}')
        sep_entrant_q1 = (cols[0].r + cols[1].l) / 2
        # Boundary between Q1 % and Q1_TIME
        if '%' in col_name_to_tb:
            cols = self._detect_cols(page,
                                     clip=(col_name_to_tb['%'].l,
                                           t_table_body + 1,
                                           col_name_to_tb['Q1_TIME'].l,
                                           b_table + 1),
                                     col_min_gap=1.1)
            if not (len(cols) == 2  # noqa: PLR2004
                    and re.match(r'[\d.]+', cols[0].text)
                    and re.match(r'[\d.]+', cols[1].text)):
                doc.close()
                raise ParsingError(f'Could not locate the boundary between Q1 % and Q1 TIME on '
                                   f'{page_no_str}: {cols}')
            sep_q1_pct_q1time = (cols[0].r + cols[1].l) / 2
        # Boundary between Q1_TIME and Q2
        page.set_rotation(90)
        black_lines = page.search_for_black_lines(clip=(page.h - b_table,
                                                        col_name_to_tb['Q1_TIME'].r,
                                                        page.h - t_table_body,
                                                        col_name_to_tb['Q2'].l),
                                                  scaling_factor=16)
        if len(black_lines) != 1:
            doc.close()
            raise ParsingError(f'Cannot locate the boundary between Q1 TIME and Q2 on '
                               f'{page_no_str}: {black_lines}')
        sep_q1time_q2 = black_lines[0]
        # Boundary between Q2_TIME and Q3
        black_lines = page.search_for_black_lines(clip=(page.h - b_table,
                                                        col_name_to_tb['Q2_TIME'].r,
                                                        page.h - t_table_body,
                                                        col_name_to_tb['Q3'].l),
                                                  scaling_factor=16)
        if len(black_lines) != 1:
            raise ParsingError(f'Cannot locate the boundary between Q2 TIME and Q3 on '
                               f'{page_no_str}: {black_lines}')
        sep_q2time_q3 = black_lines[0]
        page.set_rotation(0)
        # All col. positions
        vlines = [0,
                  col_name_to_tb['NO'].l - 1,
                  (col_name_to_tb['NO'].r + col_name_to_tb['DRIVER'].l) / 2,
                  col_name_to_tb['NAT'].l - 1,
                  (col_name_to_tb['NAT'].r + col_name_to_tb['ENTRANT'].l) / 2,
                  sep_entrant_q1,
                  col_name_to_tb['Q1_LAPS'].l,
                  col_name_to_tb['Q1_LAPS'].r,
                  sep_q1time_q2,
                  col_name_to_tb['Q2_LAPS'].l,
                  col_name_to_tb['Q2_LAPS'].r,
                  sep_q2time_q3,
                  col_name_to_tb['Q3_LAPS'].l,
                  col_name_to_tb['Q3_LAPS'].r,
                  page.w]
        if '%' in col_name_to_tb:
            # TODO: this assumes dict is ordered. Not sure which Python version started this
            vlines.insert(list(col_name_to_tb.keys()).index('%') + 2, sep_q1_pct_q1time)

        # Row positions
        hlines = page.search_for_grey_white_rows(clip=(0, t_table_body, page.w, b_table),
                                                 min_height=col_row_height / 3)

        # Get the table
        to_parse = EXPECTED_COLS['quali_classification']['to_parse']
        parse_cols = {0} | {i + 1 for i, col_name in enumerate(col_name_to_tb)
                            if col_name.lower() in to_parse}
        df = page.parse_table_by_grid(vlines=vlines,
                                      hlines=hlines,
                                      parse_cols=parse_cols,
                                      check_strikeout=None,
                                      header_included=False)
        df.columns = ['position'] + [i for i in col_name_to_tb.keys()]
        df['finishing_status'] = 0
        df['original_order'] = range(1, len(df) + 1)  # Driver's original order in the PDF
        df['is_classified'] = True

        # Parse "NOT CLASSIFIED" table, if any
        if not_classified := page.search_for(
                'NOT CLASSIFIED',
                clip=(page.w * 0.4, b_table, page.w * 0.6, page.h * 0.95),
                dpi=300
        ):
            t_table_body = not_classified[0].y1 + 1
            if white_strips:= page.search_for_white_strips(clip=(0, t_table_body, page.w, page.h),
                                                           height=col_row_height / 3):
                b_table = white_strips[0]
            else:
                doc.close()
                raise ParsingError(f'Cannot find the bottom of "NOT CLASSIFIED" table by white '
                                   f'strip on {page_no_str}')
            hlines = page.search_for_grey_white_rows(clip=(0, t_table_body, page.w, b_table),
                                                     min_height=col_row_height / 3)
            not_classified = page.parse_table_by_grid(vlines=vlines,
                                                      hlines=hlines,
                                                      header_included=False,
                                                      parse_cols=parse_cols,
                                                      check_strikeout=None)
            not_classified.columns = df.columns.drop(['finishing_status', 'original_order',
                                                      'is_classified'])
            not_classified.position = None  # No finishing position for unclassified drivers
            n = len(df)
            not_classified['original_order'] = range(n + 1, n + len(not_classified) + 1)
            not_classified['finishing_status'] = 11  # TODO: should clean up the code later
            not_classified['is_classified'] = False
        else:
            not_classified = pd.DataFrame(columns=df.columns)
        df = _pd_concat([df, not_classified])

        # Parse "DISQUALIFIED" table, if any
        if disqualified := page.search_for(
                'DISQUALIFIED',
                clip=(page.w * 0.4, b_table, page.w * 0.6, page.h * 0.95),
                dpi=300
        ):
            """
            There can be multiple "DISQUALIFIED" text. E.g., in the penalty notes, we may have
            "DISQUALIFIED", and we may have "DISQUALIFIED" as the table title. The table title
            should be horizontally centred on the page, so we do the following check.
            """
            disqualified.sort(key=lambda x: x.y0)  # The topmost "DISQUALIFIED"
            disqualified = disqualified[0]
            if np.isclose((disqualified.x0 + disqualified.x1) / 2, page.w / 2, rtol=0.1):
                t_table_body = disqualified.y1
                if white_strips := page.search_for_white_strips(
                        clip=(0, t_table_body, page.w, page.h),
                        height=col_row_height / 3
                ):
                    b_table = white_strips[0]
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find the bottom of "DISQUALIFIED" table by white '
                                       f'strip on {page_no_str}')
                hlines = page.search_for_grey_white_rows(clip=(0, t_table_body, page.w, b_table),
                                                         min_height=col_row_height / 3)
                disqualified = page.parse_table_by_grid(vlines=vlines,
                                                        hlines=hlines,
                                                        header_included=False,
                                                        parse_cols=parse_cols,
                                                        check_strikeout=None)
                disqualified.columns = df.columns.drop(['finishing_status', 'original_order',
                                                        'is_classified'])
                disqualified.position = None  # No finishing position for DSQ drivers
                n = len(df)
                disqualified['original_order'] = range(n + 1, n + len(disqualified) + 1)
                disqualified['finishing_status'] = 20  # TODO: should clean up the code later
                disqualified['is_classified'] = False
            else:
                warnings.warn(f'Found "DISQUALIFIED" on {page_no_str}, but it is not horizontally '
                              f'centred. May be a penalty note instead of a DISQUALIFIED table. '
                              f'Ignored')
                disqualified = pd.DataFrame(columns=df.columns)
        else:
            disqualified = pd.DataFrame(columns=df.columns)
        df = _pd_concat([df, disqualified])

        """
        `is_classified` here is simply a flag to indicate whether the driver belongs to the "NOT
        CLASSIFIED" table. It doesn't mean a driver is classified or not in F1 sense. Basically
        everyone in "NOT CLASSIFIED" table is not classified, and in addition, those in the main
        table who receive DSQ or DNQ are not classified either.
        """

        # Fill in the position for DNF and DSQ drivers
        # TODO: check this
        df = df.map(self._normalise_textblock)
        df.loc[df.position.isin(['DQ', 'DSQ']), 'finishing_status'] = 20
        df.loc[df.position != 'DQ', 'temp'] = df.position
        df.temp = df.temp.astype(float)
        df.loc[df.position != 'DQ', 'temp'] = df.loc[df.position != 'DQ', 'temp'].ffill() \
                                              + df.loc[df.position != 'DQ', 'temp'].isna().cumsum()
        df = df.sort_values(by='temp')
        df.temp = df.temp.ffill() + df.temp.isna().cumsum()
        df.position = df.temp.astype(int)
        del df['temp']
        df.NO = df.NO.astype(int)
        del df['NAT']

        # Overwrite `.to_json()` methods
        # TODO: bad practice
        def to_json() -> list[dict]:
            """
            We want to get the drivers and results in each session. E.g., for Q2, this means two
            things: (1) the top 15 drivers, and (2) other drivers that get non-empty laps in Q2.
            (1) and (2) are not necessarily the same. E.g., one driver can be in Q2 but doesn't do
            any lap (maybe to save tyre for the race), so his "LAPS" is empty in the PDF. Or a
            driver can do some laps in Q2 but he is outside top 15, e.g. 2025 Bahrain Hulkenberg
            went through Q1 and did some laps in Q2, but during the quali. his Q1 fastest lap was
            deleted, so he was not classified in Q2 so ranked 16th (#50).
            """
            data = []
            for q in [1, 2, 3]:
                n_drivers = QUALI_DRIVERS[self.year][q]
                temp = pd.concat([df[df.original_order <= n_drivers],
                                  df[(df.original_order > n_drivers) & df[f'Q{q}_LAPS'].notna()]])
                # Clean up DNS/DNF/DSQ drivers
                """
                Notes for some edge cases:

                1. made into Q2 **after** quali. because someone else got DSQ (e.g. Albon promoted
                   to Q2 as Hulkenburg's Q1 fastest lap was deleted after quali. in 2025 Bahrain):
                   `is_classified = True` as he got a valid in Q1, so his `is_classified` flag is
                   always `True` throughout all quali. sessions. See the comment below for official
                   definition for "classified". `status = DNS` because we define it in this way.
                   There is no official rule for DNS for quali. sessions, so unless it's mechanical
                   problem etc. so a driver can't take the start, we never say `status = DNS`. So
                   this case doesn't need any special treatment: such driver won't has any of "DQ",
                   "DNF", etc. in the PDF; all his cells for Q2 are blank, so `finishing_status` is
                   default to normal finish. He is in the normal table, and `finishing_status` is
                   normal, so he is classified. Our code handles this correctly.
                2. made into Q2, but chose not to do any lap to save tyres or for whatever other
                   reasons (e.g. Lawson had grid penalty in 2024 United States, so he did Q1 to
                   test the overall pace and made into Q2, but didn't do any lap in Q2 because with
                   that grid penalty he would start 20th anyway, so no point to do any laps in Q2):
                   `is_classified = True` as he got a valid lap in Q1. `status` is normal for the
                   same reason above. And our code handles this in the same way as above, correctly
                3. crashed in Q1, but before the crash the fastest lap was fast enough for Q2 (e.g.
                   2025 Monaco Antonelli): `is_classified = True` again. In this case, Antonelli
                   should have `status = DNS`, because he car couldn't be repaired in time for Q2.
                   However, there is not way to distinguish this from case 2 above in the PDF, and
                   Ergast defines this as normal finishing. So for practical parsing reasons and
                   also for backward compatibility, we say `status` is normal. So no special coding
                   is needed.
                """
                temp.loc[temp[f'Q{q}'].isin(['DQ', 'DSQ']), 'finishing_status'] = 20
                temp.loc[temp[f'Q{q}'] == 'DNF', 'finishing_status'] = 11
                temp.loc[temp[f'Q{q}'] == 'DNS', 'finishing_status'] = 30
                temp.loc[temp[f'Q{q}'].isin(['DNS', 'DNF']), f'Q{q}'] = 'Z'
                temp['is_dsq'] = (temp.finishing_status == 20)  # noqa: PLR2004
                temp['is_dnq'] = (temp.original_order > n_drivers)
                temp.loc[temp.is_dnq, 'finishing_status'] = 40
                """
                `is_classified` is defined following 2026 Formula 1 Sporting Regulations B2.4.3),
                published on 2026/06/25, available at https://www.fia.com/regulation/category/110.
                A driver is not classified if any of the following is true:

                1. 107% rule not met, i.e. he is in the "NOT CLASSIFIED" table
                2. DSQ
                3. no valid lap is done in Q1, e.g. all laps are deleted for exceeding track limits

                1. is already done above when we parsing "NOT CLASSIFIED" table. 2. can be detected
                by looking at the finishing status. 3. is done by checking if the driver has a
                lap time in the table: if the lap time col. is not a time but something else, e.g.
                "DNF", the driver does not set a valid time so he is not classified.
                """
                temp.loc[(temp.finishing_status != 0) & temp.is_classified,
                         'is_classified'] = False
                """
                There are four types of drivers: (1) finishing normally, (2) DNF or DNS, (3) DSQ,
                and (4) DNQ. (1) will come first, and within (1) we sort by their fastest lap time.
                (2) are drivers who participate the session normally, but do not get a lap time,
                e.g. all lap times get deleted. They come immediately after (1), and among them the
                finishing order is their original order in the PDF. (3) are DSQ drivers, whose
                entire quali. results are cancelled, e.g. rear wing technical infringement. They
                are the last and again among them the finishing order is the original order in the
                PDF. (4) are drivers whose results in *some* sessions are cancelled, e.g. 2025
                Bahrain Q2 Hulkenberg. They are placed between (2) and (3) and the order also
                follows the order in the PDF.
                """
                temp = temp.sort_values(by=['is_dsq', 'is_dnq', f'Q{q}', 'original_order'])
                temp['position'] = range(1, len(temp) + 1)
                temp['classification'] = temp.apply(
                    lambda x: SessionEntryImport(
                        object_type="SessionEntry",
                        foreign_keys=SessionEntryForeignKeys(
                            year=self.year,
                            round=self.round_no,
                            session=f'Q{q}' if self.session == 'quali' else f'SQ{q}',
                            car_number=x.NO
                        ),
                        objects=[
                            SessionEntryObject(
                                position=x.position,
                                is_classified=x.is_classified,
                                status=x.finishing_status
                            )
                        ]
                    ).model_dump(exclude_unset=True),
                    axis=1
                )
                data.extend(temp['classification'].tolist())
            return data

        df.to_json = to_json
        return df

    def _parse_sector_analysis(self) -> pd.DataFrame:
        """Parse "Qualifying Session Sector Analysis" PDF

        See `RaceParser._parse_sector_analysis` for details
        """
        doc = pymupdf.open(self.sector_analysis_file)
        dfs = []
        page: Page
        for page in doc:
            # Find "Sector Analysis"
            page = Page(page, file=self.sector_analysis_file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {page.file}'
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            sector_analysis = page.search_for('Sector Analysis', clip=top_half, dpi=100)
            if len(sector_analysis) != 1:
                doc.close()
                raise ParsingError(f'Find none or multiple "Sector Analysis" on {page_no_str}')
            b_sector_analysis = sector_analysis[0].y1
            sector_analysis_height = sector_analysis[0].bbox[3] - sector_analysis[0].bbox[1]

            # Find all white strips below "Sector Analysis"
            if not (white_strips := page.search_for_white_strips(
                    clip=(0, b_sector_analysis, page.w, page.h)
            )):
                doc.close()
                raise ParsingError(f'Expect at least a white strip below "Sector Analysis" on '
                                   f'{page_no_str}. Found: {white_strips}')

            # Between every two consecutive white strips, see if we can find a driver No. and name
            """
            We have two potential page layouts:

            1. most cases have one driver in a row, and two short tables side by side for him, e.g.
               2025 Singapore
            2. a few exceptions have two drivers side by side, each of whom has one tall table,
               e.g. 2025 Monaco

            Below we detect if there is only one driver or two in a row.
            """
            pat = re.compile(r"^(\d{1,2})\s+([A-Za-z'‘’ ]+)$")
            driver_tasks: list[tuple[TextBlock, bool]] = []  # (Driver textblock, whether it has
            for i in range(len(white_strips) - 1):           #  two tables side by side)
                band_drivers: dict[str, TextBlock] = {}  # Left/right -> driver textblock
                for side, tab_border in [('left', (0, page.w / 3)),
                                         ('right', (page.w / 2, 5 * page.w / 6))]:
                    if car_no_driver := page.get_text('blocks',
                                                      clip=(tab_border[0],
                                                            white_strips[i] + 1,
                                                            tab_border[1],
                                                            white_strips[i + 1] + 1)):
                        # In case OCR breaks the text into multiple blocks
                        if len(car_no_driver) >= 2:  # noqa: PLR2004
                            driver_tb = TextBlock(text=' '.join(i.text for i in car_no_driver),
                                                  bbox=(min(i.bbox[0] for i in car_no_driver),
                                                        min(i.bbox[1] for i in car_no_driver),
                                                        max(i.bbox[2] for i in car_no_driver),
                                                        max(i.bbox[3] for i in car_no_driver)))
                        else:
                            driver_tb = car_no_driver[0]
                        if pat.match(driver_tb.text.strip()):
                            band_drivers[side] = driver_tb
                if 'left' in band_drivers:
                    # The driver has two side by side tables only if we find no driver on the right
                    driver_tasks.append((band_drivers['left'], 'right' not in band_drivers))
                if 'right' in band_drivers:
                    driver_tasks.append((band_drivers['right'], False))

            # Parse the table(s) for each driver
            pat = re.compile(r'^SECTOR\s+1\s+SECTOR\s+2\s+SECTOR\s+3$')

            def parse_subtable(driver_tb: TextBlock, l_table: float, r_table: float) \
                    -> Optional[pd.DataFrame]:
                """
                Parse one table in sector analysis PDF for the driver `driver_tb` in the area
                vertically bounded by `l_table` and `r_table`. Returns `None` if no table is found
                (e.g. DNS so nothing for this driver).
                """
                car_no = int(driver_tb.text.split(maxsplit=1)[0])

                # Below each driver's name, should have "SECTOR 1 SECTOR 2 SECTOR 3", unless he has
                # no lap at all (e.g. DNS or crash before sector 1 finishes)
                white_strips = page.search_for_white_strips(
                    clip=(l_table, driver_tb.y1 + 1, r_table, page.h),
                    height=sector_analysis_height / 3
                )
                if len(white_strips) < 2:  # noqa: PLR2004
                    raise ParsingError(f'Expected at least two white strips below the driver '
                                       f'"{driver_tb.text}" on {page_no_str}. Found: '
                                       f'{white_strips}')
                sector_tbs = page.get_text(
                    'blocks',
                    clip=(l_table, white_strips[0] + 1, r_table, white_strips[1] + 1)
                )
                if len(sector_tbs) >= 2:  # noqa: PLR2004
                    sector_tb = TextBlock(text=' '.join(i.text for i in sector_tbs),
                                          bbox=(min(i.bbox[0] for i in sector_tbs),
                                                min(i.bbox[1] for i in sector_tbs),
                                                max(i.bbox[2] for i in sector_tbs),
                                                max(i.bbox[3] for i in sector_tbs)))
                elif len(sector_tbs) == 1:
                    sector_tb = sector_tbs[0]
                # Find nothing. Can be a DNS driver at the bottom of the page
                else:
                    warnings.warn(f'Found no "SECTOR 1 SECTOR 2 SECTOR 3" text below driver '
                                  f'"{driver_tb.text}" on {page_no_str}. Skipping him. Please '
                                  f'check if this is expected, e.g. DNS')
                    return None
                # Find something else. Can be a DNS driver and we find the next driver's textblock
                if not pat.match(sector_tb.text.strip()):
                    warnings.warn(f'Expected "SECTOR 1 SECTOR 2 SECTOR 3" text below driver '
                                  f'{driver_tb.text} on {page_no_str}. Found: {sector_tb.text}. '
                                  f'Skipping him. Please check if this is expected, e.g. DNS')
                    return None

                # Find the horizontal black line below "SECTOR 1 SECTOR 2 SECTOR 3", which
                # separates the table's header and content
                if black_lines := page.search_for_black_lines(
                    clip=(l_table, sector_tb.y1 + 1, r_table, page.h),
                    min_length=0.4
                ):
                    b_table_header = black_lines[0]
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any black line below "SECTOR 1 SECTOR 2 '
                                       f'SECTOR 3" for driver {driver_tb.text} on {page_no_str}')

                # Find the next white strip below the black line, which is the end of the table
                if white_strips := page.search_for_white_strips(
                    clip=(l_table, b_table_header + 1, r_table, page.h)
                ):
                    b_table = white_strips[0] + 1
                else:
                    doc.close()
                    raise ParsingError(f'Cannot find any white strip below the table for driver '
                                       f'{driver_tb.text} on {page_no_str}')

                # Cols.
                cols = self._detect_cols(
                    page,
                    clip=(l_table, sector_tb.y1 + 1, r_table, b_table_header - 1),
                    col_min_gap=2
                )
                if [i.text.lower() for i in cols] \
                        != EXPECTED_COLS['quali_sector_analysis']['required']:
                    doc.close()
                    raise ParsingError(
                        f'Expected cols. {EXPECTED_COLS["quali_sector_analysis"]["required"]} '
                        f'in ({l_table:.1f}, {sector_tb.y1:.1f}, {r_table:.1f}, '
                        f'{b_table_header:.1f}) on {page_no_str}. Found: {cols}'
                    )
                vlines = [l_table,
                          (cols[0].r + cols[1].l) / 2,
                          (cols[1].r + cols[2].l) / 2,
                          (cols[2].r + cols[3].l) / 2,
                          (cols[3].r + cols[4].l) / 2,
                          (cols[4].r + cols[5].l) / 2,
                          (cols[5].r + cols[6].l) / 2,  # Leave enough width for "TIME" col.,
                          cols[6].r + 1,                # in case it is "INCOMPLETE"
                          r_table]

                # Rows are coloured in white and grey alternately
                hlines = page.search_for_grey_white_rows(
                    clip=(l_table, b_table_header + 1, r_table, b_table + 1),
                    min_height=np.mean([i.b - i.t for i in cols]) / 2,
                    min_width=0.5
                )
                if not hlines:
                    warnings.warn(f'No lap found for {driver_tb.text} on {page_no_str}. '
                                  f'Please check if this is expected, e.g. DNS')
                    return None

                # Parse the table
                # TODO: probably shouldn't hardcode the indices
                """
                The `simple_extraction` and `allow_multiple_texts_per_cell` is mostly for 2025
                Bahrain quali. Hamilton. His table is so long that the last row intersects with
                "Page 5 of 7". Therefore, the parser mistakenly gets this "Page 5 of 7" as the last
                row and it breaks the usual parsing. So we use these parameters to allow for such
                case, and manually exclude this "Page 5 of 7" row later.
                """
                check_strikeout = [len(cols) - 1]
                df = page.parse_table_by_grid(vlines=vlines,
                                              hlines=hlines,
                                              header_included=False,
                                              simple_extraction=list(range(1, len(cols))),
                                              allow_multiple_texts_per_cell=list(range(len(cols))),
                                              check_strikeout=check_strikeout)

                df.columns = ['lap', 'sector_1_time', 'sector_1_speed', 'sector_2_time',
                              'sector_2_speed', 'sector_3_time', 'sector_3_speed', 'lap_time']
                df = df[~df.lap_time.astype(str).str.lower().str.contains('page', regex=False)]

                # A driver who set no lap at all (e.g. crashed before completing any lap, e.g. 2025
                # Brazilian Q1 Bortoleto) may still have a table in PDF, but only with a single
                # empty row (every cell parsed as an empty `TextBlock` above). Detect such a
                # fully-empty table and skip the driver
                def is_empty_cell(x: object) -> bool:
                    return isinstance(x, TextBlock) and x.text == ''
                if df.apply(lambda row: all(is_empty_cell(v) for v in row), axis=1).all():
                    # Safety net: cell-by-cell extraction may miss faint text or text split across
                    # a cell boundary. Re-read the whole table body in one shot (native first, then
                    # OCR). Only treat the table as genuinely empty if this finds nothing too
                    leftover = page.get_text('words',
                                             clip=(l_table, hlines[0], r_table, hlines[-1]))
                    if leftover:
                        raise ParsingError(f'Driver {car_no} on {page_no_str} parsed as an empty'
                                           f'sector analysis table cell by cell, but a whole-row'
                                           f're-read found text: {leftover}. Please check')
                    warnings.warn(f'No lap found for {driver_tb.text} on {page_no_str}. '
                                  f'Please check if this is expected, e.g. DNS')
                    return None

                # Check if, after excluding the "Page 5 of 7"-like rows, everything in the lap time
                # is the correct lap time
                temp = df[df.lap_time.str.len() != 1]
                if not temp.empty:
                    raise ParsingError(f'Unable to parse lap time column for driver {car_no} on '
                                       f'{page_no_str}. Error rows are\n'
                                       f'{temp.to_string(index=False)}')
                df.lap_time = df.lap_time.str[0]
                df['car_no'] = car_no
                df['lap_time_deleted'] = df.lap_time.apply(lambda x: x.strikeout is True)
                df = df.map(self._normalise_textblock)
                return df

            for driver_tb, spans_both in driver_tasks:
                # The driver's own table is on the left col. and/or the right col., based on where
                # his name is located and the page layout. If he spans both cols, parse the other
                # col. too as a continuation of his laps
                if driver_tb.x1 < page.w / 2:
                    halves = [(0, page.w / 2)]
                    if spans_both:
                        halves.append((page.w / 2, page.w))
                else:
                    halves = [(page.w / 2, page.w)]

                for l_table, r_table in halves:
                    sub_df = parse_subtable(driver_tb, l_table, r_table)
                    if sub_df is not None:
                        dfs.append(sub_df)

        # Clean up
        """
        Unlike race sector analysis, we are keeping all laps here, incl. "INCOMPLETE" laps. These
        laps do provide additional info. to quali. lap times PDF, e.g. the in lap of a red flag lap
        has an indicator "INCOMPLETE". See #51 for details.

        Moreover, the very last lap for each driver always has missing lap No. We keep them as is.
        This is useful because sometimes lap times PDF doesn't have the final in lap's lap time.
        """
        df = pd.concat(dfs, ignore_index=True)
        df['pit'] = df.lap.str.contains('P', regex=False)
        df.lap = (df.lap.astype(str)
                  .str.rstrip(' P')
                  .str.removesuffix('.0')
                  .replace({'None': None, '': None})
                  .astype(float))  # Because the last lap has missing lap No., so float

        # Make sure only the last in lap has missing lap No.
        # For each driver, always `True` after the first missing lap No.
        seen_missing_lap_no = df.lap.isna().groupby(df.car_no, sort=False).cummax()
        # Whenever `True` above, must be missing lap No. Otherwise, we have some non-missing lap
        # No. after a missing lap No., which is wrong
        invalid = df.loc[seen_missing_lap_no & df.lap.notna(), 'car_no'].unique()
        assert len(invalid) == 0, f'Found laps w/ missing lap No. for driver {invalid.tolist()}'

        df = df.rename(columns={'lap': 'lap_no'})
        return df

    @staticmethod
    def _sanitise_sector_analysis_df(df: pd.DataFrame) -> pd.DataFrame:
        """See #51 and #87"""
        # Flag if a lap is complete
        """
        Laps w/ lap time = "INCOMPLETE" are of course incomplete. However, out laps and pit laps
        are also not complete, in the sense that they can't qualify for the fastest lap. So this
        flag will flag all above cases as incomplete. This is useful because we sort lap times to
        get the fastest lap, and such incomplete lap, even if they do have a lap time in PDF, shall
        not be a candidate for the fastest lap. E.g. Zhou in 2025 Saudi Arabian has an out lap, and
        starts the second lap but goes into the pit eventually. He has two laps: an out lap and a
        pit lap. Both of the laps shouldn't qualify for the fastest lap. The flag here enables us
        to exclude such incomplete laps when we sort the laps to identify the fastest lap.
        """
        df['incomplete'] = False
        df.loc[df.lap_time == 'INCOMPLETE', 'incomplete'] = True
        df.loc[df[['sector_1_time', 'sector_1_speed', 'sector_2_time', 'sector_2_speed',
                   'sector_3_time', 'sector_3_speed']].isna().any(axis=1), 'incomplete'] = True

        # Fill in the missing last lap No.
        """
        Drivers can have their final lap into the pit, or crash lap, as "INCOMPLETE" w/ missing lap
        No. We fill it with the previous lap No. + 1. After this, all laps should be numbered.
        """
        df = df.drop(columns=['sector_1_time', 'sector_1_speed', 'sector_2_time', 'sector_2_speed',
                              'sector_3_time', 'sector_3_speed'])
        df['row_no'] = df.groupby('car_no').cumcount() + 1
        df['total_laps'] = df.groupby('car_no').transform('size')
        temp = df[df.lap_no.isna() & (df.row_no != df.total_laps)]
        if not temp.empty:
            warnings.warn(f'Found laps with missing lap No. that are not the last lap for '
                          f'drivers: {temp.car_no.to_list()}')
        df.lap_no = df.lap_no.fillna(df.total_laps).astype(int)
        del df['total_laps']

        # Calendar time, if any, should appear as the first rows
        df['is_calendar_time'] = df.lap_time.str.match(re.compile(r'^\d{2}:\d{2}:\d{2}$'))
        assert (
            df[df.lap_time != 'INCOMPLETE'].groupby('car_no')
            .is_calendar_time
            .apply(lambda x: x.is_monotonic_decreasing)
            .all()
        ), (
            'Found calendar time as lap time in the middle of a session. Expect calendar time '
            'should only appear for the first out lap'
        )

        # Clean up the "first" lap
        """
        See #51, #87, and #102. Sector analysis PDF can have the following cases:

        1. e.g. 2025 Bahrain. Lap 1 = calendar time of the start time of the first lap (out lap),
           lap 2 = calendar time of the start of the second lap, and lap 3 = lap time of the second
           lap. Here lap 3 in PDF is actual lap 2, and we don't have lap time for lap 1 (out lap)
        2. e.g. 2025 Australian. Lap 1 = calendar time of the start time of the first lap and has
           "P", lap 2 = lap time of the first lap, and lap 3 = lap time of the second lap. Here lap
           2 in PDF is actual lap 1, lap 3 in PDF is actual lap 2, ...
        3. and some other cases, like 2026 Brazilian

        So to make it consistent, we make the lap numbering the same as the actual lap. That is, in
        case 2, we will have lap 1 in PDF has new lap No. = 0, lap 2 in PDF has new lap No. = 1,
        etc. In case 1, we will drop lap 1 and the original laps in PDF will have the new lap No.
        subtracted by 1
        """
        lap_1_is_p = df[(df.row_no == 1) & (df.pit == True)].car_no.to_list()  # noqa: E712
        lap_1_not_p = [i for i in df.car_no.unique() if i not in lap_1_is_p]

        # Case 1 normally has two calendar time rows. Warn otherwise, even if handled below, so
        # unusual openings get a manual check. Case 2 (one calendar time row w/ "P") is routine
        clock_counts = df[df.car_no.isin(lap_1_not_p)].groupby('car_no').is_calendar_time.sum()
        unusual_clock_counts = clock_counts[clock_counts != 2]  # noqa: PLR2004
        if not unusual_clock_counts.empty:
            warnings.warn('Expected two opening calendar time rows for drivers w/ first lap not '
                          'having "P" in sector analysis PDF. Found different counts (car No.: '
                          f'count): {unusual_clock_counts.to_dict()}')


        """
        Handle outlier cases like 2026 Brazilian: calendar time, calendar time w/ pit, calendar
        time, then normal lap times. Only the first row is a start marker; the next two are actual
        laps w/o lap times (e.g. pit in the out lap so doesn't cross the start finishing line).
        Keep those rows for numbering/session assignment and calendar time anchoring. As in case 1,
        drop only the start marker and subtract one from the PDF lap numbers. Require the observed
        opening pattern rather than accepting arbitrary extra clocks.
        """
        opening = df[df.row_no <= 3].groupby('car_no')  # noqa: PLR2004
        three_clock_drivers = [
            car_no for car_no, laps in opening
            if laps.is_calendar_time.all()
            and (laps.pit.eq(True).to_list() == [False, True, False])
        ]

        # Check: case 1 should have two calendar time laps, the three-clock pattern above, or an
        # INCOMPLETE lap immediately after a calendar time lap (e.g. 2025 Bahrain quali. Bearman)
        if lap_1_not_p:
            temp = df[df.car_no.isin(lap_1_not_p)].copy()
            temp['next_lap_time'] = df.groupby('car_no').lap_time.shift(-1)
            temp = (temp[temp.is_calendar_time].groupby('car_no', as_index=False)
                    .agg({'is_calendar_time': 'sum',
                          'next_lap_time': 'last'}))
            temp = temp[~((temp.is_calendar_time == 2)     # noqa: PLR2004
                          | ((temp.is_calendar_time == 3)  # noqa: PLR2004
                             & temp.car_no.isin(three_clock_drivers))
                          | (temp.next_lap_time == 'INCOMPLETE'))]
            if not temp.empty:
                raise ParsingError(f'Found drivers w/ first lap not having "P" but not having two '
                                   f'calendar time laps: {temp.car_no.to_list()}')

        # Case 1: drop first calendar time lap
        df = df[~(df.car_no.isin(lap_1_not_p) & df.is_calendar_time & (df.row_no == 1))]

        # Both case 1 and 2: minus 1 from the original lap No. in PDF
        df.lap_no -= 1
        del df['row_no'], df['is_calendar_time']
        return df

    def _apply_fallback_fastest_laps(
            self,
            lap_times_df: pd.DataFrame,
            drivers_with_invalid_fastest_laps: set[int]
    ) -> pd.DataFrame:
        """
        Purge all lap times for drivers with invalid fastest laps and re-assign the fastest
        laps only.

        E.g., a driver has 5 laps in Q1, 6 laps in Q2, and does not make into Q3, and his Q1
        fastest lap is invalid, i.e. is not equal to the Q1 fastest lap time in classification
        PDF. We then drop ALL his 11 laps in both Q1 and Q2 from lap times df., and insert two
        new laps with the Q1 and Q2 fastest lap times from classification PDF. The lap No. for the
        two laps will be `None`. This fallback discard all other laps on purpose, as the entire
        lap-session match is not reliable for this driver.

        :param lap_times_df: Df. of lap times, where each row should be a lap of a driver. It
                             should have columns [car_no (int), lap_no (float), pit (bool),
                             lap_time (str, dd:dd:ddd), lap_time_deleted (bool), Q (1 or 2 or 3),
                             is_fastest_lap (bool)]
        :param drivers_with_invalid_fastest_laps: Set of driver No. whose fastest lap is invalid
        """
        valid_laps = lap_times_df[~lap_times_df.car_no.isin(drivers_with_invalid_fastest_laps)]

        # Get fastest lap times from classification PDF for drivers w/ invalid fastest laps. DSQ
        # drivers keep these laps, but never get the fastest lap flag (#90)
        is_dsq = self.classification_df.finishing_status == 20  # noqa: PLR2004
        dsq_drivers = set(self.classification_df[is_dsq].NO)
        invalid_laps = []
        for car_no in drivers_with_invalid_fastest_laps:
            for q in [1, 2, 3]:
                fastest_lap = self.classification_df.loc[
                    self.classification_df.NO == car_no, f'Q{q}'
                ].to_numpy()[0]
                if pd.isna(fastest_lap) or (fastest_lap in ('DNF', 'DQ', 'DSQ', 'DNS')):
                    continue
                # Add a new lap with the fastest lap time
                invalid_laps.append({
                    'car_no': car_no,
                    'lap_no': None,  # `None` bc. we don't know which lap is the fastest lap
                    'pit': False,
                    'lap_time': fastest_lap,
                    'lap_time_deleted': False,
                    'Q': q,
                    'is_fastest_lap': car_no not in dsq_drivers
                })

        invalid_laps = pd.DataFrame(invalid_laps)
        all_laps = _pd_concat([valid_laps, invalid_laps])
        if 'lap_no' not in all_laps.columns:  # In case all laps are invalid and thus `lap_no` col.
            all_laps['lap_no'] = None         # is dropped in the above concat, we add it back
        return all_laps


class PitStopParser(BaseParser):
    def __init__(
            self,
            file: str | os.PathLike,
            year: int,
            round_no: int,
            session: RaceSessionT
    ):
        self.file = file
        self.year = year
        self.round_no = round_no
        self.session = session
        self._check_session()
        self.df = self._parse()

    def _check_session(self) -> None:
        if self.session not in get_args(RaceSessionT):
            raise ValueError(f'Invalid session: {self.session}. '
                             f'Valid sessions are {get_args(RaceSessionT)}')
        return

    def _parse(self) -> pd.DataFrame:
        doc = pymupdf.open(self.file)
        dfs = []
        # TODO: would be nice to add a test for page numbers: if more than one page, we should have
        #       "page x of xx" at the bottom right of each page
        for page in doc:  # Can have multiple pages, though usually only one. E.g., 2023 Dutch
            page = Page(page, file=self.file)  # noqa: PLW2901
            page_no_str = f'p.{page.number} in {self.file}'

            # Locate "Pit Stop Summary" title
            top_half = (page.w * 0.2, page.h * 0.1, page.w * 0.8, page.h * 0.3)
            pit_stop_summary = page.search_for('Pit Stop Summary', clip=top_half, dpi=100)
            if len(pit_stop_summary) != 1:
                raise ParsingError(f'Find none or multiple "Pit Stop Summary" on {page_no_str}')
            b_title = pit_stop_summary[0].y1

            # Locate table header, vertically between the topmost black line and the white strip
            # immediately above the line
            black_lines = page.search_for_black_lines(clip=(0, b_title, page.w, page.h))
            if not black_lines:
                doc.close()
                raise ParsingError(f'Could not find a black horizontal line on {page_no_str}')
            b_table_header = black_lines[0] - 1
            t_table_body = black_lines[0] + 1
            if white_strips := page.search_for_white_strips(clip=(0, 0, page.w, b_table_header)):
                t_table_header = white_strips[-1] + 1
            else:
                doc.close()
                raise ParsingError(f'Could not find a white horizontal strip above the black line '
                                   f'on {page_no_str}')

            # Get col. names
            cols = self._detect_cols(page,
                                     clip=(0, t_table_header, page.w, b_table_header),
                                     col_min_gap=2)  # Very wide cols., so allow larger gaps
            if [i.text.lower() for i in cols] != EXPECTED_COLS['pit_stop_summary']['required']:
                raise ParsingError(f'Found unexpected or less cols. on {page_no_str}. Got {cols}. '
                                   f'Expected {EXPECTED_COLS["pit_stop_summary"]["required"]}')

            # Table bottom is the first white strip below the table header
            if white_strips := page.search_for_white_strips(
                    clip=(0, t_table_body, page.w, page.h)
            ):
                b_table = white_strips[0] + 1
            else:
                doc.close()
                raise ParsingError(f'Could not find a white horizontal strip below the table '
                                   f'header on {page_no_str}')

            # Locate the horizontal positions of each col.
            col_pos = self._detect_cols(page,
                                        clip=(0, t_table_header, page.w, b_table),
                                        col_min_gap=2,
                                        get_text=False)
            if len(cols) != len(col_pos):
                raise ParsingError(f'Number of detected cols. does not match number of col. names '
                                   f'on p.{page.number} in {self.file}: {cols} vs. {col_pos}')
            vlines = ([col_pos[0].l - 1]
                      + [(col_pos[i].r + col_pos[i + 1].l) / 2 for i in range(len(col_pos) - 1)]
                      + [col_pos[-1].r + 1])

            # Get row positions by white and grey rectangles
            hlines = page.search_for_grey_white_rows(
                clip=(vlines[0], t_table_body, vlines[-1], b_table),
                min_height=np.mean([i.b - i.t for i in cols])
            )

            # Parse
            parse_cols = [i for i, col in enumerate(cols)
                          if col.text.lower() in EXPECTED_COLS['pit_stop_summary']['to_parse']]
            df = page.parse_table_by_grid(vlines=vlines,
                                          hlines=hlines,
                                          header_included=False,
                                          parse_cols=parse_cols,
                                          check_strikeout=None)
            df.columns = [i.text for i in cols]
            dfs.append(df)

        # Clean up the table
        df = pd.concat(dfs, ignore_index=True)
        df = df.map(self._normalise_textblock)
        del dfs
        df = df[['NO', 'LAP', 'TIME OF DAY', 'STOP', 'DURATION']].reset_index(drop=True)
        df = df.rename(columns={
            'NO': 'car_no',
            'LAP': 'lap',
            'TIME OF DAY': 'local_time',
            'STOP': 'stop_no',
            'DURATION': 'duration'
        })
        df.car_no = df.car_no.astype(int)
        df.lap = df.lap.astype(int)
        df.stop_no = df.stop_no.astype(int)

        def to_json() -> list[dict]:
            pit_stop = df.copy()
            pit_stop['pit_stop'] = pit_stop.apply(
                lambda x: PitStopObject(
                    number=x.stop_no,
                    duration=duration_to_millisecond(x.duration),
                    local_timestamp=x.local_time
                ),
                axis=1
            )
            pit_stop['entry'] = pit_stop.apply(
                lambda x: PitStopForeignKeys(
                    year=self.year,
                    round=self.round_no,
                    session=self.session if self.session == 'race' else 'SR',
                    car_number=x.car_no,
                    lap=x.lap
                ), axis=1
            )
            return pit_stop.apply(
                lambda x: PitStopData(
                    object_type="PitStop",
                    foreign_keys=x.entry,
                    objects=[x.pit_stop]
                ).model_dump(exclude_unset=True),
                axis=1
            ).tolist()

        # TODO: bad practice
        df.to_json = to_json
        return df


class StartingGridParser(BaseParser):
    def __init__(self, file: str | os.PathLike, year: int, round_no: int, session: RaceSessionT):
        self.file = file
        self.year = year
        self.round_no = round_no
        self.session = session
        self._check_session()
        self.df = self._parse()

    def _check_session(self) -> None:
        if self.session not in get_args(RaceSessionT):
            raise ValueError(f'Invalid session: {self.session}. Valid sessions are '
                             f'{get_args(RaceSessionT)}')
        return

    @staticmethod
    def _detect_slots(page: Page) -> list[tuple[BBox, Optional[BBox]]]:
        """Locate the slots on a page of starting grid PDF. One slot is one driver.

        The starting grid is not a table. Each driver has a slot, which looks like:

            +---+--------------------------------+       --------------------------------+
            | 2 | 16 Charles LECLERC    1:31.427 |        14 Fernando ALONSO *  1:34.223 |
            +---+    Scuderia Ferrari HP         |           Aston Martin Aramco F1 Team |

        A driver starting normally (e.g. Leclerc above) has a thin horizontal line on top, a short
        vertical line ("tick") going down from the right end of the line, and a black square at
        the left end of the line, w/ the grid position inside in white. A driver starting from the
        pit lane (e.g. Alonso above) has no black square. We locate the slots in the following way:

        1. only search below the grey rectangle, i.e. below title like "Final Starting Grid"
        2. locate horizontal black lines that are roughly 25% to 50% of the page width. Other
           longer lines are something else, e.g. the line below "NOTES" or "PENALTIES"
        3. locate the short vertical black line that goes down from the rightmost 1% of the above
           horizontal line
        4. locate the black square by search vertical black lines going down from the leftmost 15%
           of the horizontal line. The black square has a width of approx. 10% of the horizontal
           line, so 15% is enough. Some black lines can stop short or be missed, due to grey pixels
           on the edges (because of anti-aliasing or noise), or the white grid position inside, but
           all lines together still give the black square

        :return: A list of (bbox of the text in the slot, bbox of the black square), sorted from
                 top to bottom. The latter is `None` for a driver starting from the pit lane. Empty
                 list if the page has no slot, i.e. it's not the page of starting grid
        """
        page_no_str = f'p.{page.number} in {page.file}'
        arr: npt.NDArray[np.uint8] = page.get_pixmap_array(dpi=STARTING_GRID_DPI)
        n_cols: int = arr.shape[1]
        scale: float = n_cols / page.w
        min_len: int = round(VLINE_MIN_LENGTH * scale)

        # Locate the grey rectangle at the top of the page, which is the title "Final Starting
        # Grid" or similar
        grey = 183  # TODO: probably make this into some config file later
        # Title should appear in top half of the page, so only search this part to save time
        is_grey: npt.NDArray[np.bool_] = np.all(
            np.abs(arr[:arr.shape[0] // 3].astype(np.int16) - grey) <= 10,  # noqa: PLR2004
            axis=2
        )
        grey_rows: npt.NDArray[np.intp] = np.where(is_grey.mean(axis=1) >= 0.8)[0]  # noqa: PLR2004
        if len(grey_rows) == 0:  # No title bar, so not the page of starting grid
            return []
        top: int = grey_rows[0]
        is_black: npt.NDArray[np.bool_] = np.all(arr[top:] < 128, axis=2)  # noqa: PLR2004

        def black_run_down(block: npt.NDArray[np.bool_]) -> npt.NDArray[np.intp]:
            """Length of the black run going down from the top of each col. of `block`"""
            return np.where(block.all(axis=0), block.shape[0], block.argmin(axis=0))

        # Find horizontal black lines w/ a length of 25-50% of the page width, in the same way as
        # in `Page.search_for_black_lines`, but here we also need their left and right ends, so
        # can't use the method directly
        # TODO: move into a shared method
        padded: npt.NDArray[np.bool_] = np.pad(is_black,
                                               ((0, 0), (1, 1)),
                                               mode='constant',
                                               constant_values=False)
        diff: npt.NDArray[np.int8] = np.diff(padded.astype(np.int8), axis=1)
        run_starts: tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]] = np.where(diff == 1)
        run_ends: tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]] = np.where(diff == -1)
        run_lengths: npt.NDArray[np.intp] = run_ends[1] - run_starts[1]
        is_line: npt.NDArray[np.bool_] = ((run_lengths > n_cols * 0.25)
                                          & (run_lengths < n_cols * 0.5))

        # A line can be several pixels thick, i.e. runs in consecutive rows. Merge them into one
        lines: list[list[int]] = []  # [top, bottom, left, right]
        for row, l, r in zip(run_starts[0][is_line], run_starts[1][is_line], run_ends[1][is_line]):
            for line in lines:
                if line[1] == row and l < line[3] and r > line[2]:
                    line[1], line[2], line[3] = row + 1, min(line[2], l), max(line[3], r)
                    break
            else:
                lines.append([row, row + 1, l, r])
        if not lines:
            return []
        lengths = np.array([r - l for _, _, l, r in lines])
        if not np.all(np.isclose(lengths, np.median(lengths), rtol=0.2)):
            raise ParsingError(f'Expected horizontal black lines of all slots to have similar'
                               f'lengths on {page_no_str}. Got '
                               f'{(lengths / scale).round(1).tolist()}')

        # Locate the slots by the lines we found above
        slots: list[tuple[BBox, Optional[BBox]]] = []
        for t, b, l, r in sorted(lines):
            line_str = f'the line at y = {(t + top) / scale:.1f} on {page_no_str}'

            # Left coord. of the text in slot. If no black square, it's the left end of the
            # horizontal line
            text_l: int = l

            # The short vertical black line at the right end of the horizontal line tells how tall
            # the slot is
            black_line: int = black_run_down(
                is_black[b:, r - max(round((r - l) * 0.01), 1):r]
            ).max()
            if black_line < min_len:
                raise ParsingError(f'Expected a short vertical black line going down from the '
                                   f'right end of {line_str}')
            b_slot: int = b + black_line

            # The black square below the left end of the horizontal line, if any
            # Length of black vertical lines
            sq_runs = black_run_down(is_black[b:, l:l + round((r - l) * 0.15)])
            # Only keep long enough lines, because only they are part of the black square
            sq_cols = np.where(sq_runs >= min_len)[0]
            square: Optional[BBox] = None
            if len(sq_cols) > 0:
                sq_l, sq_r, sq_b = l + sq_cols[0], l + sq_cols[-1] + 1, b + sq_runs.max()
                if not 0.8 < (sq_r - sq_l) / (sq_b - t) < 1.2:  # noqa: PLR2004
                    raise ParsingError(f'Found something black under the left end of {line_str}, '
                                       f'but it is not a square')
                square = (sq_l / scale, (t + top) / scale, sq_r / scale, (sq_b + top) / scale)
                text_l = sq_r

            # Text is right to the square, left to the tick, and vertically between the line and
            # the bottom of the short black vertical line
            slots.append((
                (
                    text_l / scale,
                    (t + top) / scale,
                    r / scale,
                    (b_slot + (b_slot - t) * 0.2 + top) / scale  # Add a bit margins below the slot
                ),
                square
            ))
        return slots

    def _parse(self) -> pd.DataFrame:
        """Parse "Final Starting Grid" PDF

        :return: Df. with cols. [car_no, starting_grid, pit_lane, driver, team, time, has_penalty],
                 one row per driver, sorted by `starting_grid`. Drivers starting from the pit lane
                 have no grid position in the PDF, so their `starting_grid` continue from the last
                 grid position, in the order they are listed in the PDF
        """
        doc = pymupdf.open(self.file)
        try:
            # Find the page with the starting grid, i.e. the only page that has slots
            grid_pages: list[tuple[Page, list[tuple[BBox, Optional[BBox]]]]] = []
            for page in doc:
                page = Page(page, file=self.file)  # noqa: PLW2901
                if slots := self._detect_slots(page):
                    grid_pages.append((page, slots))
            if len(grid_pages) != 1:
                raise ParsingError(f'Expected exactly one page with starting grid in {self.file}. '
                                   f'Found {len(grid_pages)}')
            page, slots = grid_pages[0]
            page_no_str = f'p.{page.number} in {self.file}'

            rows: list[dict] = []
            for text_area, square in slots:
                l, t, r, b = text_area
                slot_str = f'the slot inside ({l:.1f}, {t:.1f}, {r:.1f}, {b:.1f}) on {page_no_str}'

                # Grid position is the white number inside the black square
                position: Optional[int] = None
                if square:
                    tbs = page.get_text('words', clip=square, small_area=True,
                                        check_strikeout=False, invert=True)
                    text = ''.join(''.join(tb.text.split()) for tb in tbs)
                    if not text.isdigit():
                        raise ParsingError(f'Expected a grid position in the black square of '
                                           f'{slot_str}. Got "{text}"')
                    position = int(text)

                # Two lines of text in a slot: car No., driver, penalty flag (*), and time in the
                # first line, and team in the second. The latter two in the first line are optional
                tbs = [tb for tb in page.get_text('words', clip=text_area, check_strikeout=False)
                       if (l <= (tb.l + tb.r) / 2 <= r) and (t <= (tb.t + tb.b) / 2 <= b)]
                tbs.sort(key=lambda tb: ((tb.t + tb.b) / 2, tb.l))
                text_lines: list[list[TextBlock]] = []
                for tb in tbs:
                    # Same line if vertically close to the first word of the line
                    if text_lines \
                            and (abs((tb.t + tb.b) / 2
                                     - (text_lines[-1][0].t + text_lines[-1][0].b) / 2)
                                 < (tb.b - tb.t) / 2):
                        text_lines[-1].append(tb)
                    else:
                        text_lines.append([tb])
                if len(text_lines) != 2:  # noqa: PLR2004
                    raise ParsingError(f'Expected two lines of text in {slot_str}. Got '
                                       f'{text_lines}')
                first, second = (' '.join(tb.text for tb in sorted(line, key=lambda tb: tb.l))
                                 for line in text_lines)
                m = re.fullmatch(r'(?P<car_no>\d{1,2})\s+(?P<driver>\D+?)\s*(?P<asterisk>\*)?'
                                 r'(\s+(?P<time>\d+:\d{2}\.\d{3}))?', first)
                if not m:
                    raise ParsingError(f'Expected car No., driver, and optionally "*" and time '
                                       f'in the first line of {slot_str}. Got "{first}"')
                rows.append({
                    'car_no': int(m['car_no']),
                    'starting_grid': position,
                    'pit_lane': square is None,
                    'driver': m['driver'],
                    'team': second,
                    'time': m['time'],
                    'has_penalty': m['asterisk'] is not None
                })
        finally:
            doc.close()

        # Slots are sorted from top to bottom, so the grid positions should be 1, 2, 3, ...
        positions = [row['starting_grid'] for row in rows if not row['pit_lane']]
        if positions != list(range(1, len(positions) + 1)):
            raise ParsingError(f'Expected grid positions to be 1, 2, 3, ... from top to bottom on '
                               f'{page_no_str}. Got {positions}')

        # Drivers starting from the pit lane are behind all drivers on the grid, and we manually
        # assign them grid positions in the order they are listed in the PDF, from top to bottom
        for i, row in enumerate([row for row in rows if row['pit_lane']], start=1):
            row['starting_grid'] = len(positions) + i

        df = pd.DataFrame(rows).sort_values('starting_grid', ignore_index=True)
        if df.car_no.duplicated().any():
            raise ParsingError(f'Found duplicated car No. on {page_no_str}: {df.car_no.tolist()}')

        def to_json() -> list[dict]:
            return df.apply(
                lambda x: SessionEntryImport(
                    object_type='SessionEntry',
                    foreign_keys=SessionEntryForeignKeys(
                        year=self.year,
                        round=self.round_no,
                        session=self.session,
                        car_number=x.car_no
                    ),
                    objects=[SessionEntryObject(grid=x.starting_grid,
                                                is_pit_lane_start=x.pit_lane)]
                ).model_dump(exclude_none=True, exclude_unset=True),
                axis=1
            ).tolist()

        # TODO: bad practice
        df.to_json = to_json
        return df


class ValidationError(Exception):
    pass


if __name__ == '__main__':
    pass
