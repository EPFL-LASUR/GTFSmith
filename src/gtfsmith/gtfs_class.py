import pandas as pd
import zipfile
from pathlib import Path
import warnings
import io

from .gtfs_schema import GTFS_Schema, EXTENDED_ROUTE_TYPES

class GTFS:


    def __init__(self, files: dict[str, pd.DataFrame]):
        self.files = self._validate_files(files)

    @classmethod
    def _warn_extended_route_types(cls, routes: pd.DataFrame) -> None:
        """Warn when routes use extended GTFS route types."""

        extended = sorted(set(routes["route_type"].dropna().unique())& EXTENDED_ROUTE_TYPES)

        if extended:
            warnings.warn(
                f"This GTFS feed uses extended route types: {extended}. "
                "These values are defined in Google's extended GTFS route "
                "types reference and are accepted by this package.",
                UserWarning, stacklevel=3,
            )


    @classmethod
    def _validate_files(cls, files: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """
        Verifies that the given feed has the required files and columns

        Unexpected files are added with a warning
        """

        required = set(GTFS_Schema.required_files)
        expected = set(GTFS_Schema.SCHEMAS)
        supplied = set(files)

        missing = required - supplied
        if missing:
            raise ValueError(f"Missing required files: {sorted(missing)}")

        unexpected = supplied - expected
        if unexpected:
            warnings.warn(f"Unexpected files in GTFS feed: {sorted(unexpected)}", UserWarning, stacklevel=2)

        feed_dict = {}

        for file_name, df in files.items():
            if file_name in expected:
                df = GTFS_Schema.SCHEMAS[file_name].validate(df)

                if file_name == "routes.txt":
                    cls._warn_extended_route_types(df)

            feed_dict[file_name] = df

        return feed_dict
    

    @classmethod
    def _read_zip(cls, path: str | Path) -> dict[str, pd.DataFrame]:
        """
        Returns a dictionary with the name of the GTFS files and their content
        """

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        if path.suffix.lower() != ".zip":
            raise ValueError(f"Expected a ZIP file: {path}")

        files = {}

        with zipfile.ZipFile(path) as zip_file:

            for member in zip_file.namelist():

                if member.endswith("/") or not member.lower().endswith(".txt"):
                    continue

                file_name = Path(member).name

                with zip_file.open(member) as f:
                    files[file_name] = pd.read_csv(f, dtype_backend="pyarrow", keep_default_na=False, na_values=[""]) # Only blanks are missing: "nan", "NA", "null" can be real IDs
                    files[file_name].columns = files[file_name].columns.str.strip() # Normalize column name
                    df = files[file_name]
                    # Convert whitespace-only strings to missing values (empty ones already are).
                    # Vectorized per string column: DataFrame.replace(regex=True) is ~7x slower.
                    for column in df.columns:
                        if pd.api.types.is_string_dtype(df[column]):
                            df[column] = df[column].mask(df[column].str.fullmatch(r"\s*", na=False))

        return files

    @classmethod
    def from_zip(cls, path: str | Path) -> "GTFS":
        files = cls._read_zip(path)
        return cls(files)

    def export_gtfs(self, path: str | Path) -> None:
        """
        Exports a GTFS object to a ZIP file using streaming CSV output.
        """

        path = Path(path)

        with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:

            for file_name, df in self.files.items():

                print(f"Exporting {file_name}: {len(df):,} rows")

                with zf.open(file_name, mode="w", force_zip64=True) as binary_file:

                    # Wrap binary ZIP member in a text stream
                    with io.TextIOWrapper(binary_file, encoding="utf-8", newline="") as text_file:
                        df.to_csv(text_file, index=False, chunksize=50_000)

        print(f"GTFS successfully exported to {path}")

    def update_file(
        self,
        file_name: str,
        df: pd.DataFrame,
        validate: bool = True,
    ) -> None:
        """
        Update a single GTFS file without revalidating the entire feed.
        """

        if file_name not in GTFS_Schema.SCHEMAS:
            warnings.warn(f"Unexpected GTFS file: {file_name}", UserWarning, stacklevel=2)
            self.files[file_name] = df
            return

        if validate:
            df = GTFS_Schema.SCHEMAS[file_name].validate(df)

        self.files[file_name] = df