"""Data-processing operation taxonomy used by request decomposition."""


OPERATION_TAXONOMY = {
    "Quality Assessment and Remediation": {
        "description": (
            "Apply predefined quality rules to assess whether data meets its intended use, "
            "measure and locate issues, and trace any corrections, completions, merges, "
            "isolations, or removals. Rules may cover completeness, uniqueness, consistency, "
            "validity, accuracy, and timeliness."
        ),
        "example": (
            "Check required values and valid ranges; identify duplicate records and "
            "contradictions between fields; fill missing values; correct erroneous values; "
            "isolate samples that cannot be reliably repaired."
        ),
    },
    "Format and Structure Transformation": {
        "description": (
            "Use explicit mapping rules to change data representation, field types, encoding, "
            "units, or structure to fit a target schema or interface; specify how source values "
            "map to target values and how conversion failures are handled."
        ),
        "example": (
            "Convert strings to dates or numbers; standardize time formats and character "
            "encodings; convert units; rename or split fields; reshape between wide and long tables."
        ),
    },
    "Filtering and Sampling": {
        "description": (
            "Select records, fields, or other data units according to defined conditions or a "
            "sampling plan to create a narrower or purpose-specific subset, generally without "
            "changing the meaning of the selected data."
        ),
        "example": (
            "Filter by condition; select fields; take random or stratified samples; select a "
            "time window; split data into training and evaluation sets."
        ),
    },
    "Annotation and Derivation": {
        "description": (
            "Add semantic information or generate new data items from existing data using human "
            "judgment, rules, models, or calculations. Annotation assigns categories, attributes, "
            "or interpretations; derivation produces features, scores, or other new values."
        ),
        "example": (
            "Label image categories or text entities; review labels manually; calculate age "
            "groups or risk scores; extract months from timestamps; generate model features."
        ),
    },
    "Aggregation and Analysis": {
        "description": (
            "Summarize, compare, statistically calculate, or model a set of data to describe "
            "overall or group characteristics, identify relationships and patterns, or produce "
            "findings that support decisions. Analysis does not necessarily require aggregation."
        ),
        "example": (
            "Count and sum by group; calculate means and quantiles; analyze distributions, "
            "trends, and correlations; identify anomalous patterns; generate statistical reports."
        ),
    },
    "Privacy and Security Processing": {
        "description": (
            "Directly change data visibility, identifiability, or readability to reduce exposure, "
            "identification, or misuse risks, and assess the protection provided in the intended "
            "use context. This category covers changes to the data itself."
        ),
        "example": (
            "Mask fields; remove sensitive information; pseudonymize, de-identify, anonymize, "
            "generalize, or encrypt data."
        ),
    },
}


class OperationLibrary:
    def describe(self) -> str:
        return "\n\n".join(
            f"### {name}\n\n"
            f"Description: {details['description']}\n\n"
            f"Example: {details['example']}"
            for name, details in OPERATION_TAXONOMY.items()
        )


if __name__ == "__main__":
    print(OperationLibrary().describe())
