"""Subject of a sample, for every dataset whose shared pipeline reads a CBraMod-format LMDB (sample keys -> subject IDs).

Key formats (the LMDBs' '__keys__' lists, written by CBraMod's and our preprocessing scripts):
  BCIC-IV-2a        'A01E-3-0'                 -> 'A01'        (both sessions, T and E, of subject A01)
  PhysioNet-MI      'S001R04-1'                -> 'S001'
  Mumtaz2016        'H S29 EC_0', 'MDD S1  EO_0', '6921143_H S15 EO_0'  -> 'H S29', 'MDD S1', 'H S15'
                    (file names carry stray spaces and, for some files, a numeric prefix; a subject is the group, H or MDD, and
                    the number: 30 healthy, 33 MDD)
  MentalArithmetic  'Subject00_1-0'            -> 'Subject00'
  SEED              '1_20131027-0-0'           -> '1'          (the three sessions of a subject share the ID)
  SEED-V            '10_1_20180507.cnt-0-0'    -> '10'
Sleep-EDF (subject = int(recording[3:5])) and STEW (windows.npz 'subject') carry the subject directly.
"""
import re

_MUMTAZ = re.compile(r'(?:^|_)(H|MDD) S(\d+)\b')


def mumtaz(key):
    m = _MUMTAZ.search(key)
    if m is None:
        raise ValueError(f'no Mumtaz2016 subject in key {key!r}')
    return f'{m.group(1)} S{int(m.group(2))}'


RULES = {
    'BCIC-IV-2a': lambda k: k[:3],
    'PhysioNet-MI': lambda k: k.split('R')[0],
    'Mumtaz2016': mumtaz,
    'MentalArithmetic': lambda k: k.split('_')[0],
    'SEED': lambda k: k.split('_')[0],
    'SEED-V': lambda k: k.split('_')[0],
}


def subject_of(dataset, key):
    """Subject ID (a string) of an LMDB sample key."""
    return RULES[dataset](key.decode() if isinstance(key, bytes) else key)
