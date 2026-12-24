from sympy.geometry import Ellipse, Point2D, Ray, intersection

ray = Ray(Point2D(0.001, -1.0), Point2D(0.0008, -1.7))
ellipse = Ellipse(Point2D(0, 0), hradius=4.0, vradius=2.0)
print(len(intersection(ray, ellipse)))
