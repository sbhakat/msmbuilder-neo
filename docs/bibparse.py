"""Very simple bibtex parser for use in MSMBuilder doc generation

Matthew Harrigan
(c)2016, MIT License

Every field is kept (names lower-cased); ``author`` is split into a list.
Field values must not contain nested braces.
"""

from pyparsing import CaselessKeyword as kwd
from pyparsing import QuotedString, Word, alphanums, Suppress, OneOrMore, nums, \
    Group, Optional, ZeroOrMore, alphas, alphas8bit, delimitedList, Regex

entry_type = Word(alphas).setParseAction(lambda t: t[0].lower())
cite_key = Word(alphanums + ":/._-")

LCURLY = Suppress('{')
RCURLY = Suppress('}')
COMMA = Suppress(',')
AT = Suppress('@')
EQUALS = Suppress('=')

field_val = Word(nums) | QuotedString('{', endQuoteChar='}', multiline=True,
                                      convertWhitespaceEscapes=False)
field_name = Word(alphanums + '_').setParseAction(lambda t: t[0].lower())
other_field = Group(field_name + EQUALS + field_val)

author = OneOrMore(~kwd('and') + Word(alphas + alphas8bit + ".,-'"))
author.setParseAction(lambda xx: ' '.join(str(x) for x in xx))
author_list = LCURLY + delimitedList(author, 'and') + RCURLY
author_field = Group(kwd('author') + EQUALS + Group(author_list))

entry_item = author_field | other_field


class BibEntry:
    def __init__(self, type, cite_key, fields):
        self.type = type
        self.cite_key = cite_key
        self.fields = fields
        self.__dict__.update(**fields)

    def get(self, name, default=''):
        return self.fields.get(name, default)


def to_BibEntry(toks):
    fields = {name: (list(value) if name == 'author' else value)
              for name, value in toks[2:]}
    return BibEntry(toks[0], toks[1], fields)


entry = (AT + entry_type + LCURLY + cite_key + COMMA
         + ZeroOrMore(entry_item + COMMA) + Optional(entry_item) + RCURLY)
entry.setParseAction(to_BibEntry)
entries = OneOrMore(entry)
entries.ignore(Regex(r'%[^\n]*'))  # line comments between entries
