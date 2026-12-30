"""Puts the numbers of results/engine into docs/motor.md, between the marks that say where each table goes.

    uv run python benchmarks/engine/tables.py

Nobody writes a number by hand in that document: a test runs this program and fails if it changes anything.
"""

import json
import sys
from pathlib import Path
from typing import Any, Final

ROOT: Final = Path(__file__).parents[2]
RESULTS: Final = ROOT / "results" / "engine"
DOCUMENT: Final = ROOT / "docs" / "motor.md"

PARTS: Final = {
    "conflicts": "Decidir quién entra en cada casilla",
    "deliveries": "Entregar y pedir la siguiente estantería",
    "totals": "Sumar los totales de cada robot",
    "events and rewards": "Escribir sucesos y recompensa",
    "what each robot sees": "Escribir lo que ve cada robot",
    "obeying, moving, turning and lifting": "Ver quién obedece, mover, girar y levantar",
    "sharing out the warehouses": "Repartir los almacenes y buscar la memoria de cada uno",
}


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\N{NO-BREAK SPACE}")


def cells(size: list[int]) -> str:
    return "\N{MULTIPLICATION SIGN}".join(map(str, size))


def percentage(share: float) -> str:
    return f"{100 * share:.1f}\N{NO-BREAK SPACE}%".replace(".", ",")


def table(titles: list[str], rows: list[list[str]]) -> str:
    lines = [titles, ["---"] * len(titles), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def origin(environment: dict[str, Any]) -> str:
    return f"el commit `{environment['commit'][:7]}`, compilado con {environment['compiler'].split(' -')[0]}"


def instructions(found: dict[str, Any]) -> str:
    rows = [
        [cells(row["cells"]), *(number(row[name]) for name in ("robots", "sensor_range", "nothing", "window", "rware"))]
        for row in found["instructions_per_step"]
    ]
    titles = ["Casillas", "Robots", "Alcance del sensor", "Solo jugar", "Con la ventana", "Con el vector de RWARE"]
    source = (
        f"Media de {number(found['steps'])} pasos en {origin(found['environment'])}. Contado con {found['valgrind']}."
    )
    return f"{table(titles, rows)}\n\n{source}"


def profile(found: dict[str, Any]) -> str:
    rows = [[PARTS[part], percentage(share)] for part, share in found["profile"]["share"].items()]
    return table(["Parte del paso", "Instrucciones"], rows)


def speed(found: dict[str, Any] | None) -> str:
    if found is None:
        return (
            "**Pendiente.** El equipo en el que se ha hecho esto tiene el procesador limitado por temperatura, y un "
            "tiempo medido así no dice nada de otro. Cuando no lo esté: "
            "`uv run python benchmarks/engine/against_rware.py`."
        )
    rows: list[list[str]] = []
    for row in found["steps_per_second"]:
        least, usual, most = map(number, row["vector_times_RWARE"])
        paces = [number(row[name]) for name in ("robots", "RWARE", "vector", "window")]
        rows.append([f"`{row['map']}`", *paces, f"{usual} (de {least} a {most})"])
    titles = ["Mapa de RWARE", "Robots", "RWARE", "Motor, mismo vector", "Motor, ventana", "Veces más, mismo vector"]
    environment = found["environment"]
    clocks = [clock for row in found["steps_per_second"] for clock in row["clock_mhz"]]
    source = (
        f"Pasos de un almacén por segundo de un hilo, mediana de {found['turns']} turnos en {origin(environment)}. "
        f"{environment['cpu']}, entre {min(clocks)} y {max(clocks)} MHz."
    )
    return f"{table(titles, rows)}\n\n{source}"


def filled(document: str) -> str:
    counted = json.loads((RESULTS / "instructions.json").read_text(encoding="utf-8"))
    timed = RESULTS / "speed.json"
    blocks = {
        "instructions": instructions(counted),
        "profile": profile(counted),
        "speed": speed(json.loads(timed.read_text(encoding="utf-8")) if timed.exists() else None),
    }
    for name, block in blocks.items():
        first, last = f"<!-- {name} -->\n", f"<!-- end of {name} -->"
        before, rest = document.split(first)
        _, after = rest.split(last)
        document = f"{before}{first}{block}\n{last}{after}"
    return document


def main() -> int:
    DOCUMENT.write_text(filled(DOCUMENT.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
