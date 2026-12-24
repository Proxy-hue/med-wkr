import os
from collections import defaultdict
from datetime import date, datetime
import xlrd
from openpyxl import Workbook, load_workbook

# Столбцы итоговой таблицы и координаты исходных ячеек.
# Смещения отсчитываются от строки, в которой начинается запись вызова.
FIELDS = {
    "Дата": (0, 1),
    "Номер вызова": (0, 4),
    "Возраст": (0, 17),
    "Кто вызвал": (0, 20),
    "Адрес": (1, 2),
    "Повод вызова": (2, 2),
    "Тип вызова": (2, 12),
    "Вид вызова": (2, 19),
    "Диагноз": (3, 2),
    "Результат": (3, 12),
    "Доставлен": (4, 2),
    "Подстанция": (4, 18),
    "Время принятия": (5, 9),
    "Время приезда": (5, 12),
}


# Конвертирует старый .xls в объект Workbook (openpyxl) в памяти без LibreOffice.
def load_xls_as_openpyxl(file_path):
    xls_book = xlrd.open_workbook(file_path)
    xls_sheet = xls_book.sheet_by_index(0)

    wb = Workbook()
    ws = wb.active

    for row_idx in range(xls_sheet.nrows):
        row_values = []
        for col_idx in range(xls_sheet.ncols):
            cell = xls_sheet.cell(row_idx, col_idx)
            val = cell.value

            # Преобразуем Excel-даты и время из числового формата xlrd в datetime.
            if cell.ctype == xlrd.XL_CELL_DATE:
                val = xlrd.xldate_as_datetime(val, xls_book.datemode)

            row_values.append(val)
        ws.append(row_values)

    return wb


# Читает один журнал и возвращает список вызовов.
def read_journal(file_path):
    if file_path.lower().endswith(".xls"):
        workbook = load_xls_as_openpyxl(file_path)
    else:
        workbook = load_workbook(file_path, data_only=True)

    sheet = workbook.active
    calls = []

    # Ищем начало каждой записи по дате в колонке A и метке "Номер:" в C.
    for row_number in range(1, sheet.max_row + 1):
        call_date = sheet.cell(row_number, 1).value
        number_label = sheet.cell(row_number, 3).value

        if not isinstance(call_date, (datetime, date)) or number_label != "Номер:":
            continue

        call = {}

        # Забираем значения из нужных ячеек записи.
        for field_name, (row_offset, column_number) in FIELDS.items():
            value = sheet.cell(row_number + row_offset, column_number).value
            if isinstance(value, str):
                value = value.strip()
            call[field_name] = value

        # Время: оставляем только часы, минуты и секунды.
        for field_name in ("Время принятия", "Время приезда"):
            value = call[field_name]
            if isinstance(value, datetime):
                call[field_name] = value.time()

        calls.append(call)

    workbook.close()
    return calls


# Сохраняет список вызовов одного года в отдельный .xlsx-файл.
def save_calls_to_excel(calls, output_file_path, sheet_title="Вызовы"):
    os.makedirs(os.path.dirname(os.path.abspath(output_file_path)), exist_ok=True)

    result_workbook = Workbook()
    result_sheet = result_workbook.active
    result_sheet.title = sheet_title

    columns = list(FIELDS.keys())
    result_sheet.append(columns)

    for call in calls:
        result_sheet.append([call.get(column) for column in columns])

    result_sheet.freeze_panes = "A2"
    result_sheet.auto_filter.ref = result_sheet.dimensions

    result_workbook.save(output_file_path)


def main():
    folder_path = input("Введите путь к папке с журналами: ").strip().strip('"')
    output_target = input(
        "Введите путь к папке для сохранения или базовый путь файла (например, C:\\out\\calls): "
    ).strip().strip('"')

    if output_target.lower().endswith(".xlsx"):
        out_dir = os.path.dirname(os.path.abspath(output_target))
        base_name = os.path.splitext(os.path.basename(output_target))[0]
    else:
        out_dir = os.path.abspath(output_target)
        base_name = "calls"

    calls_by_year = defaultdict(list)

    for root, _, files in os.walk(folder_path):
        for file_name in sorted(files):
            if not file_name.lower().endswith((".xls", ".xlsx")):
                continue
            if file_name.startswith("~$"):  # временные файлы Excel
                continue

            file_path = os.path.join(root, file_name)
            print("Обрабатываю:", file_name)

            try:
                calls = read_journal(file_path)
                for call in calls:
                    call_date = call.get("Дата")
                    if isinstance(call_date, (datetime, date)):
                        year_key = str(call_date.year)
                    else:
                        year_key = "unknown"
                    calls_by_year[year_key].append(call)

                print("  Извлечено записей:", len(calls))
            except Exception as error:
                print("  Не удалось обработать файл:", error)

    print("\nСохранение файлов по годам...")
    total_saved = 0

    for year_key in sorted(calls_by_year.keys()):
        year_calls = calls_by_year[year_key]
        year_file_path = os.path.join(out_dir, f"{base_name}_{year_key}.xlsx")
        save_calls_to_excel(year_calls, year_file_path, sheet_title=f"Вызовы {year_key}")
        total_saved += len(year_calls)
        print(f"  [{year_key}] Записей: {len(year_calls)} -> {year_file_path}")

    print("\nГотово!")
    print("Всего сохранено записей:", total_saved)

if __name__ == "__main__":
    main()