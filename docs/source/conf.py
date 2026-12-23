# Configuration file for the Sphinx documentation builder.
import os
import sys
from importlib import metadata
sys.path.insert(0, os.path.abspath('../../src'))
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'dsp-pipeline'
copyright = '2026, Mateusz Wójcik'
author = 'Mateusz Wójcik'
release = metadata.version('dsp_pipeline')

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
]

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = []
html_title = 'dsp_pipeline'
html_favicon = '../assets/favicon.ico'
