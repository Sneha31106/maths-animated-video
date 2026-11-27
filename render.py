#!/usr/bin/env python3
"""Render a captioned derivative explainer from its original narration."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 1280, 720, 24
TRANSCRIPT = Path(__file__).with_name("transcript.json")
OUTPUT = Path(__file__).with_name("final-maths-derivative.mp4")
FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

INK = "#091529"
PANEL = "#10213b"
PANEL_LIGHT = "#162c49"
WHITE = "#f4f8ff"
MUTED = "#a9bad1"
CYAN = "#4de1f2"
BLUE = "#678cff"
GOLD = "#ffd166"
CORAL = "#ff8c72"
MINT = "#57e3b2"
PURPLE = "#aa9bff"

SCENES = [
    (0.0, 29.0, "Meet the idea"),
    (29.0, 56.0, "Average speed"),
    (56.0, 85.0, "A curve and a point"),
    (85.0, 149.0, "Secant becomes tangent"),
    (149.0, 229.0, "Finding the derivative"),
    (229.0, 258.0, "What the slope means"),
    (258.0, float("inf"), "Your turn"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


FONTS = {
    "tiny": font(15),
    "small": font(18),
    "body": font(22),
    "body_bold": font(22, True),
    "medium": font(28, True),
    "large": font(42, True),
    "hero": font(56, True),
    "caption": font(23),
    "caption_bold": font(23, True),
    "equation": font(24, True),
    "math_small": font(19, True),
    "credit": font(16),
}


def background() -> Image.Image:
    top = np.array((7, 17, 36), dtype=np.float32)
    bottom = np.array((20, 33, 62), dtype=np.float32)
    blend = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
    pixels = (top * (1 - blend) + bottom * blend).astype(np.uint8)
    pixels = np.repeat(pixels, WIDTH, axis=1)
    image = Image.fromarray(pixels, "RGB").convert("RGBA")
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for x in range(-80, WIDTH + 120, 76):
        draw.line((x, 530, x + 150, 720), fill=(80, 120, 180, 22), width=1)
    for y in range(555, HEIGHT, 32):
        draw.line((0, y, WIDTH, y), fill=(80, 120, 180, 20), width=1)
    image.alpha_composite(layer)
    return image


BG = background()


def text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    face: ImageFont.FreeTypeFont,
    fill: str | tuple[int, int, int] = WHITE,
    anchor: str | None = None,
    stroke: int = 0,
) -> None:
    draw.text(xy, value, font=face, fill=fill, anchor=anchor, stroke_width=stroke,
              stroke_fill=INK)


def rounded_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str = PANEL,
    outline: str | None = None,
    radius: int = 24,
) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle((x1 + 4, y1 + 8, x2 + 4, y2 + 8), radius,
                           fill="#050d1b")
    draw.rounded_rectangle(box, radius, fill=fill, outline=outline, width=2 if outline else 1)


def pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    value: str,
    color: str,
    face: ImageFont.FreeTypeFont | None = None,
) -> None:
    face = face or FONTS["small"]
    width = int(draw.textlength(value, font=face)) + 30
    draw.rounded_rectangle((x, y, x + width, y + 34), radius=17, fill=color)
    text(draw, (x + width / 2, y + 17), value, face, INK, anchor="mm")


def glow_dot(draw: ImageDraw.ImageDraw, x: float, y: float, color: str, radius: int = 10) -> None:
    for extra, alpha in ((11, 24), (6, 48)):
        draw.ellipse((x - radius - extra, y - radius - extra, x + radius + extra,
                     y + radius + extra), fill=(70, 180, 255, alpha))
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color,
                 outline=WHITE, width=2)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int],
          color: str, width: int = 4) -> None:
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 14
    left = (end[0] - size * math.cos(angle - 0.55),
            end[1] - size * math.sin(angle - 0.55))
    right = (end[0] - size * math.cos(angle + 0.55),
             end[1] - size * math.sin(angle + 0.55))
    draw.polygon((end, left, right), fill=color)


def graph_xy(x: float, y: float, origin: tuple[int, int], xs: float, ys: float) -> tuple[float, float]:
    return origin[0] + x * xs, origin[1] - y * ys


def draw_graph(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    scale: str = "large",
    show_point: bool = True,
    show_secant: bool = False,
    h: float = 0.8,
    tangent: bool = False,
    triangle: bool = False,
    title: bool = True,
) -> None:
    x1, y1, x2, y2 = box
    compact = scale == "small"
    if compact:
        origin = (x1 + 65, y2 - 54)
        xs, ys = (64, 18)
        x_end, y_top = x2 - 20, y1 + 22
        grid_x, grid_y = 0.5, 1
    else:
        origin = (x1 + 75, y2 - 48)
        xs, ys = (150, 36)
        x_end, y_top = x2 - 24, y1 + 25
        grid_x, grid_y = 0.5, 1

    draw.line((origin[0], y_top, origin[0], origin[1]), fill="#7890b0", width=3)
    draw.line((origin[0], origin[1], x_end, origin[1]), fill="#7890b0", width=3)
    arrow(draw, (origin[0], origin[1]), (x_end, origin[1]), "#91a6c4", 3)
    arrow(draw, (origin[0], origin[1]), (origin[0], y_top), "#91a6c4", 3)
    if title:
        text(draw, (x1 + 18, y1 + 10), "y = x²", FONTS["medium"], CYAN)
    text(draw, (x_end - 7, origin[1] + 8), "x", FONTS["small"], WHITE, anchor="ma")
    text(draw, (origin[0] - 12, y_top - 7), "y", FONTS["small"], WHITE)

    for x in range(0, 4):
        px, py = graph_xy(x, 0, origin, xs, ys)
        if x > 0 and px < x_end - 8:
            draw.line((px, origin[1] - 5, px, origin[1] + 5), fill="#8397b3", width=2)
            text(draw, (px, origin[1] + 10), str(x), FONTS["tiny"], MUTED, anchor="ma")
    for y in range(1, 9):
        px, py = graph_xy(0, y, origin, xs, ys)
        if py > y_top + 6:
            draw.line((origin[0] - 5, py, origin[0] + 5, py), fill="#8397b3", width=2)
            if y % 2 == 0:
                text(draw, (origin[0] - 12, py), str(y), FONTS["tiny"], MUTED, anchor="rm")

    curve = []
    for i in range(141):
        x = i / 40 - 0.25
        y = x * x
        px, py = graph_xy(x, y, origin, xs, ys)
        if y_top - 8 <= py <= origin[1] + 5 and origin[0] <= px < x_end:
            curve.append((px, py))
    if len(curve) > 1:
        shadow = [(x + 4, y + 6) for x, y in curve]
        draw.line(shadow, fill="#071125", width=11, joint="curve")
        draw.line(curve, fill=CYAN, width=7, joint="curve")
        draw.line(curve, fill="#b9fbff", width=2, joint="curve")

    fixed = graph_xy(2, 4, origin, xs, ys)
    if tangent:
        left = graph_xy(1.38, 4 + 4 * (1.38 - 2), origin, xs, ys)
        right = graph_xy(2.62, 4 + 4 * (2.62 - 2), origin, xs, ys)
        draw.line((left[0] + 4, left[1] + 6, right[0] + 4, right[1] + 6),
                  fill="#091122", width=8)
        draw.line((left, right), fill=GOLD, width=4)
        text(draw, (right[0] - 5, right[1] - 29), "tangent", FONTS["small"], GOLD,
             anchor="ra")

    moving = None
    if show_secant:
        h = max(0.025, min(1.35, h))
        moving = graph_xy(2 + h, (2 + h) ** 2, origin, xs, ys)
        draw.line((fixed[0] + 4, fixed[1] + 6, moving[0] + 4, moving[1] + 6),
                  fill="#08101d", width=10)
        draw.line((fixed, moving), fill=CORAL, width=5)
        mid = ((fixed[0] + moving[0]) / 2, (fixed[1] + moving[1]) / 2)
        if h > 0.12:
            text(draw, (mid[0] + 12, mid[1] - 24), "secant", FONTS["small"], CORAL)
        glow_dot(draw, moving[0], moving[1], BLUE, 9)

    if show_point:
        glow_dot(draw, fixed[0], fixed[1], GOLD, 11)
        label_x = fixed[0] + 18
        label_y = fixed[1] + (25 if compact else -37)
        text(draw, (label_x, label_y), "(2, 4)", FONTS["small"], GOLD)

    if triangle:
        one = graph_xy(1, 1, origin, xs, ys)
        two = graph_xy(2, 1, origin, xs, ys)
        three = graph_xy(2, 4, origin, xs, ys)
        draw.line((one, two), fill=MINT, width=4)
        draw.line((two, three), fill=MINT, width=4)
        draw.line((one, three), fill=MINT, width=3)
        text(draw, ((one[0] + two[0]) / 2, one[1] + 10), "across 1",
             FONTS["small"], MINT, anchor="ma")
        text(draw, (two[0] + 13, (two[1] + three[1]) / 2), "up 4",
             FONTS["small"], MINT)


def draw_car(draw: ImageDraw.ImageDraw, x: float, y: float, scale: float = 1.0) -> None:
    def p(px: float, py: float) -> tuple[float, float]:
        return x + px * scale, y + py * scale

    draw.ellipse((x - 86 * scale, y + 26 * scale, x + 90 * scale, y + 52 * scale),
                 fill=(3, 8, 18, 110))
    body = [p(-83, 4), p(-67, -28), p(-35, -35), p(-9, -64),
            p(40, -62), p(67, -30), p(79, -21), p(85, 6), p(72, 17),
            p(-74, 17)]
    draw.polygon(body, fill="#246ed2", outline="#8ec6ff")
    draw.polygon([p(-58, -28), p(-33, -31), p(-10, -56), p(5, -56), p(5, -28)],
                 fill="#a5eaff")
    draw.polygon([p(12, -55), p(37, -55), p(58, -29), p(12, -29)], fill="#78d8ee")
    draw.polygon([p(-71, -3), p(74, -3), p(79, 10), p(-74, 10)], fill="#ffb951")
    for cx in (-48, 47):
        wx, wy = p(cx, 15)
        r = 20 * scale
        draw.ellipse((wx - r, wy - r, wx + r, wy + r), fill="#121b2c",
                     outline="#8da7c3", width=max(2, int(3 * scale)))
        draw.ellipse((wx - 8 * scale, wy - 8 * scale, wx + 8 * scale, wy + 8 * scale),
                     fill="#8da7c3")
    hx, hy = p(75, -9)
    draw.ellipse((hx - 6, hy - 4, hx + 7, hy + 4), fill="#fff5c3")


def draw_road_scene(draw: ImageDraw.ImageDraw, t: float) -> None:
    rounded_card(draw, (34, 123, 795, 565), fill="#10223d")
    draw.polygon(((57, 502), (778, 502), (650, 301), (201, 301)), fill="#263951")
    draw.polygon(((57, 502), (102, 502), (244, 301), (201, 301)), fill="#3c5269")
    draw.polygon(((731, 502), (778, 502), (650, 301), (611, 301)), fill="#3c5269")
    for ratio in (0.22, 0.43, 0.64, 0.82):
        y = 301 + ratio * 201
        x_mid = 426 + (ratio - 0.5) * 55
        length = 8 + ratio * 18
        draw.line((x_mid - length, y, x_mid + length, y), fill="#e1cf9b",
                  width=max(2, int(2 + ratio * 5)))
    for i in range(3):
        bx = 113 + i * 145
        draw.ellipse((bx, 318, bx + 24, 326), fill="#ffd166")
    phase = (t - 29) / 27
    car_x = 245 + 350 * (0.5 - 0.5 * math.cos(math.pi * min(1, max(0, phase))))
    car_y = 443 - 72 * (car_x - 245) / 350
    draw_car(draw, car_x, car_y, 0.74 + 0.22 * (car_x - 245) / 350)

    rounded_card(draw, (821, 123, 1247, 565), fill="#10223d")
    text(draw, (850, 151), "DISTANCE  vs  TIME", FONTS["small"], MUTED)
    origin = (882, 493)
    xend, ytop = (1203, 213)
    arrow(draw, origin, (xend, origin[1]), "#91a6c4", 3)
    arrow(draw, origin, (origin[0], ytop), "#91a6c4", 3)
    text(draw, (xend, origin[1] + 9), "time", FONTS["small"], WHITE, anchor="ra")
    text(draw, (origin[0] + 12, ytop), "distance", FONTS["tiny"], WHITE)
    curve = []
    for i in range(81):
        q = i / 80
        px = origin[0] + 285 * q
        py = origin[1] - 205 * (q * q * 0.7 + q * 0.3)
        curve.append((px, py))
    draw.line([(x + 3, y + 5) for x, y in curve], fill="#0b1325", width=12, joint="curve")
    draw.line(curve, fill=CYAN, width=6, joint="curve")
    s = min(1, max(0, phase))
    q1, q2 = 0.18, 0.78
    p1 = curve[int(q1 * 80)]
    p2 = curve[int((q1 + (q2 - q1) * s) * 80)]
    if s > 0.05:
        draw.line((p1[0], p1[1], p2[0], p2[1]), fill=CORAL, width=4)
    glow_dot(draw, p1[0], p1[1], GOLD, 8)
    glow_dot(draw, p2[0], p2[1], BLUE, 8)
    pill(draw, 874, 520, "Average speed over an interval", GOLD, FONTS["tiny"])
    text(draw, (53, 141), "A car's journey", FONTS["medium"], WHITE)


def point_h(t: float) -> float:
    progress = min(1.0, max(0.0, (t - 91.0) / 48.0))
    return 0.78 * math.exp(-4.2 * progress) + 0.025


def draw_header(draw: ImageDraw.ImageDraw, section: str) -> None:
    text(draw, (46, 37), "WHAT DOES A DERIVATIVE MEAN?", FONTS["small"], MUTED)
    draw.rounded_rectangle((1002, 32, 1239, 68), radius=18, fill="#142743",
                           outline="#315075", width=1)
    text(draw, (1120, 50), section.upper(), FONTS["tiny"], CYAN, anchor="mm")


def draw_intro(draw: ImageDraw.ImageDraw, t: float) -> None:
    rounded_card(draw, (52, 127, 625, 557), fill="#10233f", outline="#35577e")
    if t < 8.5:
        pill(draw, 88, 161, "MEET YOUR PRESENTER", CYAN, FONTS["tiny"])
        text(draw, (88, 231), "Sneha Sushil", FONTS["large"], WHITE)
        text(draw, (88, 282), "Bhadke", FONTS["large"], WHITE)
        draw.line((88, 352, 350, 352), fill=GOLD, width=4)
        text(draw, (88, 383), "Turing Lambda batch", FONTS["medium"], GOLD)
        text(draw, (88, 442), "A 3D guide to changing quantities", FONTS["small"], MUTED)
    elif t < 17.5:
        pill(draw, 88, 161, "TODAY'S QUESTION", GOLD, FONTS["tiny"])
        text(draw, (88, 236), "What Does a", FONTS["large"], WHITE)
        text(draw, (88, 291), "Derivative Mean?", FONTS["large"], WHITE)
        text(draw, (88, 373), "How steep is a curve at one point?", FONTS["body"], MUTED)
    else:
        pill(draw, 88, 161, "OUR EXAMPLE", MINT, FONTS["tiny"])
        text(draw, (88, 237), "f(x) = x²", FONTS["hero"], CYAN)
        text(draw, (88, 319), "Find the slope at x = 2", FONTS["medium"], WHITE)
        text(draw, (88, 382), "The fixed point is (2, 4)", FONTS["body"], GOLD)
        text(draw, (88, 441), "Secant  →  tangent  →  derivative", FONTS["small"], MUTED)
    rounded_card(draw, (660, 127, 1228, 557), fill="#10233f", outline="#35577e")
    draw_graph(draw, (675, 151, 1214, 529), scale="small", show_point=True, title=False,
               tangent=t > 18, show_secant=t > 21, h=max(0.1, 0.9 - (t - 21) * 0.16))
    if t > 18:
        text(draw, (1002, 470), "x = 2", FONTS["small"], GOLD)


def draw_curve_scene(draw: ImageDraw.ImageDraw, t: float, kind: str) -> None:
    rounded_card(draw, (34, 119, 827, 567), fill="#10223d")
    title = "The curve y = x²" if kind == "curve" else "Two points define a secant"
    text(draw, (62, 139), title, FONTS["medium"], WHITE)
    reveal = min(1.0, max(0.2, (t - 56) / 9))
    graph_right = int(800 - 120 * (1 - reveal))
    draw_graph(draw, (47, 176, graph_right, 541), scale="large", show_point=True,
               show_secant=kind == "secant", h=point_h(t),
               tangent=kind == "secant" and t > 125)
    rounded_card(draw, (850, 119, 1247, 567), fill="#10223d")
    if kind == "curve":
        pill(draw, 879, 151, "FIXED POINT", GOLD, FONTS["tiny"])
        text(draw, (879, 216), "x = 2", FONTS["large"], WHITE)
        text(draw, (879, 270), "f(2) = 2² = 4", FONTS["medium"], GOLD)
        text(draw, (879, 341), "Point on the curve", FONTS["small"], MUTED)
        text(draw, (879, 391), "(2, 4)", FONTS["large"], GOLD)
        text(draw, (879, 469), "Slope at this input?", FONTS["body"], CYAN)
    else:
        h = point_h(t)
        pill(draw, 879, 151, "MOVE THE BLUE POINT", BLUE, FONTS["tiny"])
        text(draw, (879, 213), f"x = 2 + h", FONTS["medium"], BLUE)
        text(draw, (879, 262), f"h = {h:.2f}", FONTS["body"], MUTED)
        text(draw, (879, 329), "Secant slope", FONTS["small"], CORAL)
        text(draw, (879, 366), "[ f(2+h) − f(2) ] / h", FONTS["math_small"], WHITE)
        if t > 126:
            text(draw, (879, 425), "The limit is the tangent", FONTS["small"], GOLD)
            text(draw, (879, 465), "h → 0", FONTS["medium"], MINT)


EQUATIONS: list[tuple[float, str, str]] = [
    (152.8, "f(2) = 4", "At x = 2"),
    (156.7, "f(2 + h) = (2 + h)²", "Nearby point"),
    (169.0, "[(2 + h)² − 4] / h", "Secant slope"),
    (177.3, "(2 + h)² = 4 + 4h + h²", "Expand"),
    (183.8, "4 + 4h + h² − 4 = 4h + h²", "Subtract 4"),
    (188.5, "(4h + h²) / h", "Divide by h"),
    (191.4, "= h(4 + h) / h", "Factor"),
    (197.3, "= 4 + h", "Simplify"),
    (213.3, "lim  h→0  (4 + h) = 4", "Take the limit"),
    (224.0, "f′(2) = 4", "The derivative"),
]


def draw_calculation(draw: ImageDraw.ImageDraw, t: float) -> None:
    rounded_card(draw, (34, 119, 585, 567), fill="#10223d")
    text(draw, (58, 140), "The point stays fixed", FONTS["medium"], WHITE)
    draw_graph(draw, (46, 181, 566, 541), scale="small", show_point=True,
               show_secant=True, h=0.045, tangent=True, title=False)
    rounded_card(draw, (609, 119, 1247, 567), fill="#10223d")
    text(draw, (639, 139), "Build the slope step by step", FONTS["medium"], WHITE)
    current = -1
    for i, (start, equation, label) in enumerate(EQUATIONS):
        if t >= start:
            current = i
        else:
            break
    visible = EQUATIONS[:current + 1]
    first_y = 174
    for i, (_, equation, label) in enumerate(visible):
        y = first_y + i * 35
        active = i == current
        color = MINT if active else "#7590ad"
        draw.rounded_rectangle((635, y + 2, 654, y + 22), radius=8, fill=color)
        text(draw, (644, y + 12), str(i + 1), FONTS["tiny"], INK, anchor="mm")
        text(draw, (669, y), equation, FONTS["equation"] if active else FONTS["math_small"],
             WHITE if active else MUTED)
        text(draw, (1217, y + 1), label.upper(), FONTS["tiny"], color, anchor="ra")
    if t >= 197.2 and t < 213.3:
        pill(draw, 778, 519, "h ≠ 0 WHILE SIMPLIFYING", GOLD, FONTS["tiny"])


def draw_meaning(draw: ImageDraw.ImageDraw, t: float) -> None:
    rounded_card(draw, (34, 119, 827, 567), fill="#10223d")
    text(draw, (62, 139), "The tangent gives the instantaneous slope", FONTS["medium"], WHITE)
    draw_graph(draw, (48, 177, 810, 541), scale="large", show_point=True,
               tangent=True, triangle=True)
    rounded_card(draw, (850, 119, 1247, 567), fill="#10223d")
    pill(draw, 879, 151, "AT x = 2", GOLD, FONTS["tiny"])
    text(draw, (879, 220), "Rise", FONTS["small"], MUTED)
    text(draw, (879, 250), "4 vertical units", FONTS["medium"], MINT)
    text(draw, (879, 315), "Run", FONTS["small"], MUTED)
    text(draw, (879, 345), "1 horizontal unit", FONTS["medium"], CYAN)
    draw.line((879, 406, 1212, 406), fill="#35516f", width=2)
    text(draw, (879, 431), "Slope = rise / run", FONTS["body"], WHITE)
    text(draw, (879, 479), "4 / 1 = 4", FONTS["large"], GOLD)


def draw_summary(draw: ImageDraw.ImageDraw, t: float) -> None:
    rounded_card(draw, (34, 119, 767, 567), fill="#10223d")
    text(draw, (64, 139), "Three ideas to remember", FONTS["medium"], WHITE)
    cards = [
        ("SECANT", "Slope between two points", CORAL),
        ("TANGENT", "Slope at one point", GOLD),
        ("DERIVATIVE", "Instantaneous rate of change", MINT),
    ]
    for i, (heading, detail, color) in enumerate(cards):
        y = 204 + i * 93
        rounded_card(draw, (63, y, 735, y + 72), fill="#142944", outline=color, radius=18)
        text(draw, (86, y + 13), heading, FONTS["small"], color)
        text(draw, (251, y + 13), detail, FONTS["body"], WHITE)

    rounded_card(draw, (795, 119, 1247, 567), fill="#10223d")
    if t < 282.0:
        text(draw, (829, 150), "Our result", FONTS["small"], MUTED)
        text(draw, (829, 210), "f(x) = x²", FONTS["medium"], CYAN)
        text(draw, (829, 265), "f′(2) = 4", FONTS["large"], GOLD)
        draw_graph(draw, (820, 316, 1227, 537), scale="small",
                   show_point=True, tangent=True, title=False)
    elif t < 287.8:
        pill(draw, 829, 151, "YOUR TURN", PURPLE, FONTS["tiny"])
        text(draw, (829, 225), "What is the slope", FONTS["medium"], WHITE)
        text(draw, (829, 271), "at x = 3?", FONTS["large"], GOLD)
        draw_graph(draw, (823, 321, 1227, 539), scale="small",
                   show_point=False, tangent=False, title=False)
    else:
        text(draw, (829, 149), "Thanks for watching", FONTS["medium"], WHITE)
        text(draw, (829, 197), "Sneha Sushil Bhadke", FONTS["small"], GOLD)
        text(draw, (829, 224), "Turing Lambda batch", FONTS["tiny"], MUTED)
        draw.line((829, 255, 1216, 255), fill="#35516f", width=2)
        text(draw, (829, 276), "Visuals: original artwork", FONTS["credit"], WHITE)
        text(draw, (829, 302), "Audio: original voice-over", FONTS["credit"], WHITE)
        text(draw, (829, 328), "No external assets or music", FONTS["credit"], WHITE)
        text(draw, (829, 370), "AI-assisted transcription & animation", FONTS["credit"], MUTED)
        draw_graph(draw, (823, 410, 1227, 545), scale="small",
                   show_point=True, tangent=True, title=False)


def caption_lines(
    draw: ImageDraw.ImageDraw,
    words: list[dict[str, Any]],
    starts: list[float],
    t: float,
) -> None:
    current = bisect.bisect_right(starts, t) - 1
    if current < 0:
        return
    begin = current
    while begin > 0 and not any(mark in words[begin - 1]["text"] for mark in ".!?"):
        begin -= 1
    visible = words[max(begin, current - 12):current + 1]
    face = FONTS["caption"]
    max_width = 1155
    lines: list[list[tuple[str, bool]]] = [[]]
    line_width = 0.0
    for i, word in enumerate(visible, start=max(begin, current - 12)):
        value = word["text"]
        width = draw.textlength(value, font=face) + (draw.textlength(" ", font=face) if lines[-1] else 0)
        if lines[-1] and line_width + width > max_width:
            lines.append([])
            line_width = 0
            width = draw.textlength(value, font=face)
        lines[-1].append((value, i == current))
        line_width += width
    while len(lines) > 2:
        lines.pop(0)
    y_start = 634 if len(lines) == 1 else 624
    for row, line in enumerate(lines):
        widths = [draw.textlength(value, font=face) for value, _ in line]
        total = sum(widths) + max(0, len(widths) - 1) * draw.textlength(" ", font=face)
        x = (WIDTH - total) / 2
        y = y_start + row * 34
        for (value, active), width in zip(line, widths):
            text(draw, (x, y), value, FONTS["caption_bold"] if active else face,
                 GOLD if active else WHITE)
            x += width + draw.textlength(" ", font=face)


def make_caption_srt(words: list[dict[str, Any]], out: Path) -> None:
    def stamp(seconds: float) -> str:
        millis = round(seconds * 1000)
        hours, remainder = divmod(millis, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        secs, millis = divmod(remainder, 1000)
        return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

    blocks = []
    for i in range(0, len(words), 8):
        group = words[i:i + 8]
        blocks.append(
            f"{i // 7 + 1}\n{stamp(group[0]['start'])} --> {stamp(group[-1]['end'])}\n"
            f"{' '.join(w['text'] for w in group)}"
        )
    out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def get_audio_duration(audio: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(audio)],
        check=True, capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def render_frame(t: float, words: list[dict[str, Any]], starts: list[float]) -> Image.Image:
    image = BG.copy()
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scene = next((name for start, end, name in SCENES if start <= t < end), SCENES[-1][2])
    draw_header(draw, scene)
    if t < 29:
        draw_intro(draw, t)
    elif t < 56:
        draw_road_scene(draw, t)
    elif t < 85:
        draw_curve_scene(draw, t, "curve")
    elif t < 149:
        draw_curve_scene(draw, t, "secant")
    elif t < 229:
        draw_calculation(draw, t)
    elif t < 258:
        draw_meaning(draw, t)
    else:
        draw_summary(draw, t)
    progress = min(1.0, t / (words[-1]["end"] if words else 1))
    draw.rounded_rectangle((34, 581, 1247, 588), radius=4, fill="#263a56")
    draw.rounded_rectangle((34, 581, 34 + int(1213 * progress), 588), radius=4, fill=CYAN)
    draw.rounded_rectangle((34, 603, 1247, 710), radius=22,
                           fill=(5, 12, 27, 238), outline=(79, 112, 152, 100), width=1)
    caption_lines(draw, words, starts, t)
    image.alpha_composite(overlay)
    return image.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--transcript", type=Path, default=TRANSCRIPT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()

    data = json.loads(args.transcript.read_text(encoding="utf-8"))
    words: list[dict[str, Any]] = data["words"]
    if not words:
        raise ValueError("Transcript has no word timestamps")
    starts = [float(word["start"]) for word in words]
    duration = get_audio_duration(args.audio)
    if abs(float(data["duration"]) - duration) > 0.1:
        raise ValueError("Transcript duration does not match the narration")
    if starts[0] > 0.5 or words[-1]["end"] < duration - 3:
        raise ValueError("Transcript does not cover the beginning and end of the audio")

    make_caption_srt(words, Path(__file__).with_name("captions.srt"))
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        sample_times = (0.6, 10, 25, 34, 50, 64, 79, 100, 130, 150, 160, 180,
                        200, 220, 240, 260, 275, 284, 289)
        samples = []
        for t in sample_times:
            frame = render_frame(t, words, starts)
            frame.thumbnail((480, 270))
            samples.append(frame)
        sheet = Image.new("RGB", (480 * 3, 270 * 7), INK)
        for i, frame in enumerate(samples):
            sheet.paste(frame, ((i % 3) * 480, (i // 3) * 270))
        sheet.save(args.preview, quality=92)
        print(f"Preview contact sheet: {args.preview}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = math.ceil(duration * FPS)
    with tempfile.TemporaryDirectory(prefix="derivative-frames-") as temp_dir:
        frame_pattern = Path(temp_dir) / "frame-%06d.jpg"
        intermediate = Path(temp_dir) / "rendered.mp4"
        for i in range(frame_count):
            frame = render_frame(i / FPS, words, starts)
            frame.save(str(frame_pattern) % i, "JPEG", quality=94, subsampling=0)
            if i % (FPS * 30) == 0:
                print(f"Rendered {i / FPS:.0f}/{duration:.0f} seconds")

        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
            "-framerate", str(FPS), "-i", str(frame_pattern),
            "-i", str(args.audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-frames:v", str(frame_count),
            "-vf", "scale=1920:1080:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-bf", "0",
            "-profile:v", "high", "-c:a", "copy",
            "-video_track_timescale", "24000",
            "-movflags", "+faststart", str(intermediate),
        ]
        subprocess.run(command, check=True)
        trim_last_frame = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
            "-i", str(intermediate),
            "-map", "0:v:0", "-map", "0:a:0",
            "-c", "copy",
            "-bsf:v",
            f"setts=duration='if(eq(N,{frame_count - 1}),8,DURATION)'",
            "-video_track_timescale", "24000",
            "-movflags", "+faststart", str(args.output),
        ]
        subprocess.run(trim_last_frame, check=True)
    print(f"Video: {args.output}")
    print(f"Duration: {duration:.3f}s | Frames: {frame_count} at {FPS}fps")


if __name__ == "__main__":
    main()
