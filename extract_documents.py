# extract_documents.py
from azure.ai.formrecognizer import DocumentAnalysisClient
from azure.core.credentials import AzureKeyCredential
import pandas as pd
import json
import requests

# Connect to Document Intelligence
client = DocumentAnalysisClient(
    endpoint="<your-endpoint-here>",
    credential=AzureKeyCredential("<your-key-here>")
)

def extract_tables_from_pdf(blob_url):
    """Extract all tables from a PDF stored in Blob Storage."""
    r = requests.get(blob_url, timeout=10)
    print(r.status_code, r.headers.get("content-type"))
    poller = client.begin_analyze_document_from_url("prebuilt-layout", blob_url)
    result = poller.result()

    tables = []
    for table in result.tables:
        data = {}
        for cell in table.cells:
            row = cell.row_index
            col = cell.column_index
            if row not in data:
                data[row] = {}
            data[row][col] = cell.content
        df = pd.DataFrame(data).T
        tables.append(df)
    return tables


def process_documents(documents):
    """Process a list of documents and print the extracted table results."""
    for doc in documents:
        print(f"\n===== {doc['name']} ({doc['type']}) =====")
        try:
            tables = extract_tables_from_pdf(doc["url"])
            print(f"Found {len(tables)} table(s) in {doc['name']}")
            for i, table in enumerate(tables, start=1):
                print(f"\n{doc['name']} - Table {i}:\n{table}\n")
        except Exception as e:
            print(f"ERROR processing {doc['name']}: {str(e)[:200]}")


def save_tables_to_excel(tables, output_path):
    """Save extracted tables to an Excel workbook."""
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for i, table in enumerate(tables, start=1):
            sheet_name = f"Table_{i}"
            table.to_excel(writer, sheet_name=sheet_name, index=False)


def save_tables_to_json(tables, output_path):
    """Save extracted tables to a JSON file."""
    json_tables = []
    for i, table in enumerate(tables, start=1):
        json_tables.append({
            "table_number": i,
            "rows": table.fillna("").to_dict(orient="records"),
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_tables, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    documents = [
        {
            "name": "BMR 1",
            "type": "BMR",
            "url": "your-blob-url-for-the-doc-in-pdf",
        },
        {
            "name": "BMR 2",
            "type": "BMR",
            "url": "your-blob-url-for-the-doc-in-pdf",
        },
        {
            "name": "BMR 3",
            "type": "BMR",
            "url": "your-blob-url-for-the-doc-in-pdf",
        },
        {
            "name": "APQR",
            "type": "APQR",
            "url": "your-blob-url-for-the-doc-in-pdf",
        },
        {
            "name": "SOP",
            "type": "SOP",
            "url": "your-blob-url-for-the-doc-in-pdf",
        },
    ]

    process_documents(documents)

    # Optional: save each document's tables to Excel and JSON files
    for doc in documents:
        try:
            tables = extract_tables_from_pdf(doc["url"])

            excel_filename = f"{doc['name'].replace(' ', '_')}_tables.xlsx"
            save_tables_to_excel(tables, excel_filename)
            print(f"✓ Saved tables for {doc['name']} to {excel_filename}")
            
            json_filename = f"{doc['name'].replace(' ', '_')}_tables.json"
            save_tables_to_json(tables, json_filename)
            print(f"✓ Saved tables for {doc['name']} to {json_filename}")
        except Exception as e:
            print(f"✗ ERROR saving files for {doc['name']}: {str(e)[:150]}")

        json_filename = f"{doc['name'].replace(' ', '_')}_tables.json"
        save_tables_to_json(tables, json_filename)
        print(f"Saved tables for {doc['name']} to {json_filename}")
