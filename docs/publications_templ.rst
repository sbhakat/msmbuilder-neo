.. _publications:

Publications
============

Reading on Markov state models and the methods in MSMBuilder Neo. To suggest
a paper, open an issue on GitHub or add it to ``docs/publications.bib`` in a
pull request. To cite MSMBuilder itself, see :ref:`citing`.

.. publications.bib lists the publications
.. publications_templ.rst defines how they are displayed
.. publications.rst is generated during the sphinx build (see conf.py)
   and should not be edited directly!
{% for section in sections %}

{{ section.title }}
{{ '-' * (section.title | length) }}

{{ section.intro }}
{% for pub in section.publications %}
#. **{{ pub.title }}**

   {{ pub.authors }}.
   {{ pub.source }}
{% endfor %}
{% endfor %}
