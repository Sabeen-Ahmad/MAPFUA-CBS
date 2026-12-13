# MAPFUA-CBS: Multi-Agent Path Finding with Unassigned Agents

CS-860 Artificial Intelligence Research-Based Project implementing and evaluating **Multi-Agent Path Finding with Unassigned Agents (MAPFUA)** using **Conflict-Based Search (CBS)**.

Inspired by Felner & Stern (AAAI-26), where some agents have assigned targets (**assigned agents**) while others have no targets (**unassigned agents**) and can either stay idle or move to clear the way for assigned agents.

---

## Implemented Policies

In [`src/cbs/mapfua_cbs.py`](src/cbs/mapfua_cbs.py), three CBS policies for handling unassigned agents are implemented on top of [`src/cbs/cbs.py`](src/cbs/cbs.py):

1. **`static`** — Treats unassigned agents' start locations as static obstacles (immovable).
2. **`classic_return`** — Treats unassigned agents as standard MAPF agents with `goal = start` (they may step aside temporarily, but must return to their starting cell).
3. **`cbs_ro`** — Treats unassigned agents as having no fixed target (`goal = None`, `h = 0`); low-level `MAPFUAAStar` stops at any valid cell with no future vertex constraint (`vc.time >= state.time`), minimizing assigned **Sum of Service Time (SST)** with **Fuel** tie-breaking.

---

## Project Structure

```text
MAPFUA-CBS/
├── data/
│   ├── sample_input.yaml          # Original 3x3 sample MAPF instance (@atb033)
│   └── toy_corridor.yaml          # 5x3 corridor MAPFUA test (assigned + unassigned)
├── notebooks/                     # Colab / plotting notebooks
├── results/                       # Generated schedules and animations
├── src/
│   ├── cbs/
│   │   ├── a_star.py              # Base space-time A* (@atb033)
│   │   ├── cbs.py                 # Base CBS solver (@atb033)
│   │   └── mapfua_cbs.py          # MAPFUA policies (static, classic_return, cbs_ro)
│   ├── visualize.py               # Base visualizer (@atb033)
│   └── visualize_mapfua.py        # MAPFUA visualizer (blue=assigned, green=unassigned)
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Setup Instructions

### Option 1: Local Setup (Windows PowerShell)

```powershell
git clone https://github.com/Sabeen-Ahmad/MAPFUA-CBS.git
cd MAPFUA-CBS

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option 2: Google Colab

```python
!git clone https://github.com/Sabeen-Ahmad/MAPFUA-CBS.git
%cd MAPFUA-CBS
!pip install -q -r requirements.txt
```

---

## Running the Code

### 1. Compare All Three MAPFUA Policies on the `5×3` Corridor
```powershell
python src\cbs\mapfua_cbs.py data\toy_corridor.yaml --all
```

Example output on `data/toy_corridor.yaml`:

| Policy | Solved | SST | Fuel (moves) | NUA | Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `static` | False | — | — | — | Blocked by `unassigned0` at `(2, 1)` |
| `classic_return` | True | 4 | 6 | 1 | `unassigned0` moves to `(2, 0)` and returns to `(2, 1)` |
| `cbs_ro` | True | 4 | 5 | 1 | `unassigned0` moves to `(2, 0)` and stays there |

### 2. Save a Schedule & Visualize It
```powershell
python src\cbs\mapfua_cbs.py data\toy_corridor.yaml --policy cbs_ro --output results\toy_corridor_cbsro.yaml

# Interactive window:
python src\visualize_mapfua.py data\toy_corridor.yaml results\toy_corridor_cbsro.yaml

# Headless GIF export (useful in Colab):
python src\visualize_mapfua.py data\toy_corridor.yaml results\toy_corridor_cbsro.yaml --save results\toy_corridor_cbsro.gif
```

### 3. Run the Original Baseline CBS Solver
```powershell
cd src\cbs
python cbs.py ..\..\data\sample_input.yaml ..\..\results\sample_output.yaml
cd ..\..
python src\visualize.py data\sample_input.yaml results\sample_output.yaml
```

---

## Attribution & References

* **Problem Formulation & Policies:** Ariel Felner and Roni Stern, *"Multi-Agent Path Finding with Unassigned Agents (MAPFUA)"*, AAAI-26.
* **Conflict-Based Search (CBS):** Guni Sharon, Roni Stern, Ariel Felner, and Nathan R. Sturtevant, *"Conflict-based search for optimal multi-agent pathfinding"*, Artificial Intelligence (AIJ), 219: 40–66, 2015.
* **Base Python CBS & Visualizer Implementation:** Adapted from [atb033/multi_agent_path_planning](https://github.com/atb033/multi_agent_path_planning) (MIT License).
