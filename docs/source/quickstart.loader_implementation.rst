Custom File Formats
===================

CSV and NPY files are supported. To read another format, register a reader for its extension:

.. code-block:: python

   import polars as pl
   from dsp_pipeline.load.file_reader import IFileReader, register_reader

   @register_reader
   class ParquetReader(IFileReader):
       suffix = ".parquet"

       def read(self, file_path, metadata=None, **options):
           return pl.read_parquet(file_path, **options)

After that, ``Pipeline().read("data/*.parquet")`` works.
