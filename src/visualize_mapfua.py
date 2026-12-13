"""
MAPFUA visualizer adapted from @atb033's visualize.py.
Colors assigned agents BLUE (with blue goal squares) and unassigned agents GREEN
(without targets), matching Felner & Stern (AAAI-26).
"""

import argparse
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle


class MAPFUAAnimation:
    def __init__(self, map_data, schedule_data, title="MAPFUA Schedule"):
        self.map = map_data
        self.schedule = schedule_data["schedule"]

        width, height = map_data["map"]["dimensions"]
        aspect = max(width / height, 1.0)
        self.fig, self.ax = plt.subplots(figsize=(4.5 * aspect, 4.5))
        self.ax.set_aspect("equal")
        self.ax.set_title(title)

        xmin, ymin = -0.5, -0.5
        xmax, ymax = width - 0.5, height - 0.5
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
        self.ax.set_xticks(range(width))
        self.ax.set_yticks(range(height))
        self.ax.grid(True, linestyle=":", alpha=0.4)

        self.patches = []
        self.artists = []
        self.agents = {}
        self.agent_labels = {}

        # Obstacles
        for o in map_data["map"].get("obstacles") or []:
            self.patches.append(
                Rectangle((o[0] - 0.5, o[1] - 0.5), 1, 1, facecolor="#444444", edgecolor="black")
            )

        self.T = 0
        # Draw goals for assigned agents first
        for d in map_data["agents"]:
            is_assigned = d.get("assigned", d.get("goal") is not None)
            if is_assigned and d.get("goal") is not None:
                gx, gy = d["goal"]
                self.patches.append(
                    Rectangle(
                        (gx - 0.28, gy - 0.28),
                        0.56,
                        0.56,
                        facecolor="#1f77b4",
                        edgecolor="black",
                        alpha=0.35,
                    )
                )

        # Draw agent circles (blue = assigned, green = unassigned)
        for d in map_data["agents"]:
            name = d["name"]
            is_assigned = d.get("assigned", d.get("goal") is not None)
            color = "#1f77b4" if is_assigned else "#2ca02c"
            sx, sy = d["start"]

            circle = Circle((sx, sy), 0.32, facecolor=color, edgecolor="black", lw=1.2)
            self.agents[name] = circle
            self.patches.append(circle)

            short_label = name.replace("unassigned", "U").replace("agent", "A")
            txt = self.ax.text(sx, sy, short_label, color="white", fontsize=8, fontweight="bold",
                               ha="center", va="center")
            self.agent_labels[name] = txt
            self.artists.append(txt)

            if name in self.schedule:
                self.T = max(self.T, self.schedule[name][-1]["t"])

        self.time_text = self.ax.text(0.02, 0.96, "t = 0.0", transform=self.ax.transAxes, fontsize=9,
                                      bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        self.artists.append(self.time_text)

        self.anim = animation.FuncAnimation(
            self.fig,
            self._animate,
            init_func=self._init,
            frames=int(self.T + 1) * 10,
            interval=100,
            blit=True,
        )

    def _init(self):
        for p in self.patches:
            self.ax.add_patch(p)
        for a in self.artists:
            self.ax.add_artist(a)
        return self.patches + self.artists

    @staticmethod
    def _get_state(t, path):
        idx = 0
        while idx < len(path) and path[idx]["t"] < t:
            idx += 1
        if idx == 0:
            return np.array([float(path[0]["x"]), float(path[0]["y"])])
        if idx < len(path):
            p_prev, p_next = path[idx - 1], path[idx]
            alpha = (t - p_prev["t"]) / (p_next["t"] - p_prev["t"])
            pos0 = np.array([float(p_prev["x"]), float(p_prev["y"])])
            pos1 = np.array([float(p_next["x"]), float(p_next["y"])])
            return pos0 + alpha * (pos1 - pos0)
        return np.array([float(path[-1]["x"]), float(path[-1]["y"])])

    def _animate(self, frame):
        t = frame / 10.0
        self.time_text.set_text(f"t = {t:.1f}")
        for name, circle in self.agents.items():
            if name in self.schedule:
                pos = self._get_state(t, self.schedule[name])
                circle.center = (pos[0], pos[1])
                self.agent_labels[name].set_position((pos[0], pos[1]))
        return self.patches + self.artists


def main():
    parser = argparse.ArgumentParser(description="Visualize MAPFUA schedule (blue=assigned, green=unassigned).")
    parser.add_argument("map", help="Input YAML file")
    parser.add_argument("schedule", help="Output schedule YAML file")
    parser.add_argument("--save", help="Save animation (.gif using pillow, or .mp4)")
    parser.add_argument("--title", default="MAPFUA CBS-RO")
    args = parser.parse_args()

    with open(args.map, "r") as f:
        map_data = yaml.load(f, Loader=yaml.FullLoader)
    with open(args.schedule, "r") as f:
        schedule_data = yaml.load(f, Loader=yaml.FullLoader)

    anim = MAPFUAAnimation(map_data, schedule_data, title=args.title)
    if args.save:
        writer = "pillow" if args.save.lower().endswith(".gif") else "ffmpeg"
        anim.anim.save(args.save, writer=writer, fps=10)
        print(f"Saved animation to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
