import gettext
import os
import unicodedata
from functools import cache

import pycountry

NationName = str
NormalizedName = str


def normalize(text: str) -> NormalizedName:
    """Lowercase, strip accents and surrounding spaces so 'España' and 'espana' match."""
    decomposed = unicodedata.normalize('NFKD', text.strip().casefold())
    return ''.join(char for char in decomposed if not unicodedata.combining(char))


@cache
def build_lookup() -> dict[NormalizedName, NationName]:
    """Map every known spelling of a country (ISO codes, English name, translations) to its English name.

    pycountry ships gettext translations of the ISO 3166-1 names for ~160 languages,
    so 'Spagna', 'Espana' and 'Spain' all resolve to 'Spain'.
    """
    languages = sorted(os.listdir(pycountry.LOCALES_DIR))
    translators = []
    for language in languages:
        try:
            translators.append(gettext.translation('iso3166-1', pycountry.LOCALES_DIR, languages=[language]))
        except OSError:
            continue

    lookup: dict[NormalizedName, NationName] = {}
    for country in pycountry.countries:
        english_name = getattr(country, 'common_name', country.name)
        spellings = [country.name, english_name, country.alpha_2, country.alpha_3]
        spellings += [getattr(country, 'official_name', '')]
        for translator in translators:
            spellings += [translator.gettext(country.name), translator.gettext(english_name)]
        for spelling in spellings:
            if spelling:
                lookup.setdefault(normalize(spelling), english_name)
    return lookup


def standardize_nation(raw: str) -> NationName | None:
    """Return the English country name for `raw`, or None if it is not recognised."""
    lookup = build_lookup()
    key = normalize(raw)
    if key in lookup:
        return lookup[key]
    try:
        return pycountry.countries.search_fuzzy(raw)[0].name
    except LookupError:
        return None


if __name__ == '__main__':
    for sample in ['Espana', 'España', 'Spain', 'Spagna', 'Italia', 'Germania', 'Deutschland', 'USA', 'Olanda', 'xyz']:
        print(f'{sample!r:15} -> {standardize_nation(sample)}')
