
import random
import math

def create_image(width, height):
    return bytearray([0] * (width * height))

def set_pixel(img, w, h, x, y, val):
    if 0 <= x < w and 0 <= y < h:
        img[y * w + x] = val

def draw_line(img, w, h, x0, y0, x1, y1, val=255):
    # Bresenham's Line Algorithm
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    while True:
        set_pixel(img, w, h, x0, y0, val)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy

def save_pgm(filename, img, w, h):
    with open(filename, 'wb') as f:
        header = f"P5\n{w} {h}\n255\n"
        f.write(header.encode('ascii'))
        f.write(img)

WIDTH = 640
HEIGHT = 480

# Input 1: Random intersecting lines (Abstract geometric)
img1 = create_image(WIDTH, HEIGHT)
random.seed(42)
for _ in range(10):
    x0, y0 = random.randint(0, WIDTH-1), random.randint(0, HEIGHT-1)
    x1, y1 = random.randint(0, WIDTH-1), random.randint(0, HEIGHT-1)
    draw_line(img1, WIDTH, HEIGHT, x0, y0, x1, y1)
save_pgm("images/input1.pgm", img1, WIDTH, HEIGHT)
print("Generated images/input1.pgm (Random Lines)")

# Input 2: Burst/Star pattern (Lines radiating from center)
img2 = create_image(WIDTH, HEIGHT)
cx, cy = WIDTH // 2, HEIGHT // 2
for angle in range(0, 360, 15):
    rad = math.radians(angle)
    length = min(WIDTH, HEIGHT) // 2 - 10
    x1 = int(cx + length * math.cos(rad))
    y1 = int(cy + length * math.sin(rad))
    draw_line(img2, WIDTH, HEIGHT, cx, cy, x1, y1)
save_pgm("images/input2.pgm", img2, WIDTH, HEIGHT)
print("Generated images/input2.pgm (Star Pattern)")

# Input 3: Grid (Manhattan style)
img3 = create_image(WIDTH, HEIGHT)
step = 50
for x in range(0, WIDTH, step):
    draw_line(img3, WIDTH, HEIGHT, x, 0, x, HEIGHT-1)
for y in range(0, HEIGHT, step):
    draw_line(img3, WIDTH, HEIGHT, 0, y, WIDTH-1, y)
save_pgm("images/input3.pgm", img3, WIDTH, HEIGHT)
print("Generated images/input3.pgm (Grid)")

# Input 4: Shapes (Triangle and Rectangle)
img4 = create_image(WIDTH, HEIGHT)
# Triangle
p1 = (100, 400)
p2 = (300, 100)
p3 = (500, 400)
draw_line(img4, WIDTH, HEIGHT, *p1, *p2)
draw_line(img4, WIDTH, HEIGHT, *p2, *p3)
draw_line(img4, WIDTH, HEIGHT, *p3, *p1)
save_pgm("images/input4.pgm", img4, WIDTH, HEIGHT)
print("Generated images/input4.pgm (Triangle)")
