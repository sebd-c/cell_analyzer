# This module contain functions related to
# geometric properties of cellular objects
# this module was created by Débora Sousa, sebd-c @ github
##################################################################
# imports
import numpy as np
import cv2 as cv
import math as m
from polylabel import polylabel
#################################################################
# functions
def get_contour_centroid(contour: np.ndarray) -> tuple:
    """
    Given a contour, returns
    center coordinates in a tuple
    of following structure:
    (cx, cy)
    """
    # getting contour centroid
    contour_moments = cv.moments(contour)

    # separating the centroid's coordinates
    cx = int(contour_moments['m10'] / contour_moments['m00'])
    cy = int(contour_moments['m01'] / contour_moments['m00'])

    # If the geometric centroid falls inside the contour,
    # use the standard centroid
    if cv.pointPolygonTest(contour,
                           (cx, cy),
                           measureDist=False) > 0:
        return int(round(cx)), int(round(cy))
    else:
        polygon = contour.reshape(-1, 2).tolist()

        if polygon[0] != polygon[-1]:
            polygon.append(polygon[0])

        cx, cy = polylabel([polygon])

        return int(round(cx)), int(round(cy))


def get_area_box(contour: np.ndarray, contour_area: float) -> float:
    """
    given a contour,
    returns its calculated area box
    """

    # get minimum area rectangle
    ((cx, cy), (width, height), theta) = cv.minAreaRect(contour)

    # acquire its area
    contour_min_rect_area = width * height

    # calculates area box by definition given in IPP6
    contour_area_box = contour_area / contour_min_rect_area

    return contour_area_box


def get_distance(point_o: tuple, point_d: tuple) -> float:
    """
    given two points in space,
    x1, y1 and x2, y2,
    returns the distance between them
    """
    x1, y1 = point_o
    x2, y2 = point_d

    # calculates distance
    distance = m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    return distance


def get_contour_rratio(contour: np.ndarray, origin: tuple) -> float:
    """
    given a contour,
    gets its max and min
    distance from the centroid
    to the contour surface,
    and calculate the ratio between them
    i.e. the radius ratio
    """

    # holder variable to max_radius
    max_radius = float('-inf')

    # holder variable to min_radius
    min_radius = float('inf')

    # loop to run in coordinates
    for destiny in contour:

        # the actual type of "destiny" in contour is actually an array
        # this is why we need to first convert to list.

        # converting array to list
        destiny_list = destiny.tolist()

        # unpacking values
        destiny_x, destiny_y = destiny_list[0]

        # assembling destiny coords tuple
        destiny_coords = (destiny_x, destiny_y)

        # calculates distance
        distance = get_distance(point_o=origin,
                                point_d=destiny_coords)

        # compares curr dist to the radiuses
        # and updates than if necessary

        # max radius clause
        if distance >= max_radius:
            max_radius = distance

        # min radius clause
        if distance <= min_radius and distance != 0:
            min_radius = distance

    # calculates the ratio between the radiuses
    radius_ratio = max_radius / min_radius

    return radius_ratio


def get_contour_ellipse_feats(contour: np.ndarray) -> tuple:
    """
    given a contour, returns its "aspect"
    calculated bt the ratio between
    an ellipses major and minor axis,
    and its eccentricity, given by mathematical formula
    """
    # get the corresponding ellipse
    center, axis, theta = cv.fitEllipse(contour)

    # unpacking width/height
    width, height = axis

    # getting major/minor axes
    minor_axis = width if width < height else height
    major_axis = width if width > height else height

    # calculates aspect
    # TODO: check here for errors of 0 division
    aspect = major_axis / minor_axis

    # calculates the eccentricity
    eccentricity = m.sqrt(1 - (minor_axis ** 2) / (major_axis ** 2))

    return aspect, eccentricity


def get_contour_roundness(contour: np.ndarray, contour_area: float) -> float:
    """
    given a contour, returns its "roundness"
    calculated as shown in IPP
    """

    # getting contour perimeter
    contour_perimeter = cv.arcLength(contour, True)

    # calculating roundness
    roundness = (contour_perimeter ** 2) / (4 * contour_area * m.pi)

    return roundness


# convexity defects deeper than this fraction of the equivalent radius
# (radius of a circle with the same area) are counted as protrusions
DEFECT_DEPTH_FRACTION = 0.1


def get_equivalent_radius(contour_area: float) -> float:
    """
    given a contour area,
    returns the radius of a circle with the same area
    (used to make lengths size independent)
    """
    equivalent_radius = m.sqrt(contour_area / m.pi)

    return equivalent_radius


def get_contour_perimeter(contour: np.ndarray) -> float:
    """
    given a contour,
    returns its perimeter (in pixels)
    """
    perimeter = cv.arcLength(contour, True)

    return perimeter


def get_contour_hull_feats(contour: np.ndarray, contour_area: float) -> tuple:
    """
    given a contour, returns its "solidity"
    (contour area / convex hull area, lower = more concavities/protrusions)
    and its "convexity"
    (convex hull perimeter / contour perimeter, lower = rougher border)
    """
    # getting the convex hull
    hull = cv.convexHull(contour)

    # getting hull area and perimeter
    hull_area = cv.contourArea(hull)
    hull_perimeter = cv.arcLength(hull, True)

    # getting contour perimeter
    contour_perimeter = cv.arcLength(contour, True)

    # calculates solidity and convexity
    solidity = contour_area / hull_area if hull_area > 0 else np.nan
    convexity = hull_perimeter / contour_perimeter if contour_perimeter > 0 else np.nan

    return solidity, convexity


def get_contour_defect_feats(contour: np.ndarray, contour_area: float) -> tuple:
    """
    given a contour, returns
    the number of protrusions (convexity defects deeper than
    DEFECT_DEPTH_FRACTION of the equivalent radius)
    and the depth of the deepest convexity defect,
    divided by the equivalent radius (size independent).
    Returns NaNs if the defects can't be computed (e.g. self intersecting contour)
    """
    # getting equivalent radius
    equivalent_radius = get_equivalent_radius(contour_area)

    # convex hull as contour point indices (sorted, as required by convexityDefects)
    hull_indices = np.sort(cv.convexHull(contour, returnPoints=False), axis=0)

    try:
        defects = cv.convexityDefects(contour, hull_indices)
    except cv.error:
        return np.nan, np.nan

    # no defects means a convex contour
    if defects is None:
        return 0, 0.0

    # defect depths are fixed point values (x 256), normalized by the equivalent radius
    depths = defects[:, 0, 3] / 256.0 / equivalent_radius

    # counts protrusions and gets the deepest defect
    protrusions = int(np.sum(depths > DEFECT_DEPTH_FRACTION))
    max_defect_depth = float(depths.max())

    return protrusions, max_defect_depth


def get_contour_radii_feats(contour: np.ndarray) -> tuple:
    """
    given a contour, returns
    the radius of the largest inscribed circle (max of the distance transform, "thickness"),
    and its ratio to the radius of the minimum enclosing circle
    (lower = thinner / more spread out object)
    """
    # drawing the filled contour in a local mask (1 pixel border so the edge counts as background)
    x, y, width, height = cv.boundingRect(contour)
    local_contour = contour - np.array([x - 1, y - 1], dtype=contour.dtype)
    mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    cv.drawContours(mask, [local_contour], -1, 255, thickness=-1)

    # largest inscribed circle radius
    distance_map = cv.distanceTransform(mask, cv.DIST_L2, 5)
    inscribed_radius = float(distance_map.max())

    # minimum enclosing circle radius
    _, circumscribed_radius = cv.minEnclosingCircle(contour)

    # calculates the ratio
    inscribed_ratio = inscribed_radius / circumscribed_radius if circumscribed_radius > 0 else np.nan

    return inscribed_radius, inscribed_ratio


def get_contour_feret_diameters(contour: np.ndarray) -> tuple:
    """
    given a contour, returns its
    maximum Feret diameter (largest distance between two contour points) and
    minimum Feret diameter (smallest caliper width), both in pixels
    """
    # Feret diameters only depend on the convex hull
    hull_points = cv.convexHull(contour).reshape(-1, 2).astype(float)

    # degenerate hulls (a point or a line)
    if len(hull_points) < 3:
        return np.nan, np.nan

    # max Feret: largest pairwise distance between hull points
    differences = hull_points[:, None, :] - hull_points[None, :, :]
    feret_max = float(np.sqrt((differences ** 2).sum(axis=-1)).max())

    # min Feret: for each hull edge, the farthest hull point from the edge line
    # gives the caliper width in that direction; the smallest width is the min Feret
    edges = np.roll(hull_points, -1, axis=0) - hull_points
    edge_lengths = np.sqrt((edges ** 2).sum(axis=1))
    valid = edge_lengths > 0
    edges, edge_lengths, edge_origins = edges[valid], edge_lengths[valid], hull_points[valid]
    relative_points = hull_points[None, :, :] - edge_origins[:, None, :]
    cross = np.abs(edges[:, None, 0] * relative_points[:, :, 1] - edges[:, None, 1] * relative_points[:, :, 0])
    widths = (cross / edge_lengths[:, None]).max(axis=1)
    feret_min = float(widths.min())

    return feret_max, feret_min


def get_contour_ellipse_axes(contour: np.ndarray) -> tuple:
    """
    given a contour, returns the
    major and minor axes lengths (in pixels)
    of its fitted ellipse
    """
    # get the corresponding ellipse
    center, axis, theta = cv.fitEllipse(contour)

    # getting major/minor axes
    major_axis = float(max(axis))
    minor_axis = float(min(axis))

    return major_axis, minor_axis


def get_contour_radius_cv(contour: np.ndarray, origin: tuple) -> float:
    """
    given a contour and its centroid,
    returns the coefficient of variation (std / mean)
    of the centroid to contour distances
    (a radius_ratio that uses every contour point, less sensitive to segmentation noise)
    """
    # centroid to contour distances
    points = contour.reshape(-1, 2).astype(float)
    distances = np.sqrt(((points - np.array(origin, dtype=float)) ** 2).sum(axis=1))

    # calculates the coefficient of variation
    mean_distance = distances.mean()
    radius_cv = float(distances.std() / mean_distance) if mean_distance > 0 else np.nan

    return radius_cv


def get_morpho_features(contour: np.ndarray,
                        pixel_int: float,
                        mask_name: str,
                        area: float,
                        )-> dict:
    # getting current contour centroid coords
    centroid_x, centroid_y = get_contour_centroid(contour)

    # getting current contours area box
    area_box = get_area_box(contour, area)

    # getting current contour radius ratio
    radius_ratio = get_contour_rratio(contour, (centroid_x, centroid_y))

    # getting current contours' aspect and eccentricity, respectively
    aspect, eccentricity = get_contour_ellipse_feats(contour)

    # getting current contours' roundness
    roundness = get_contour_roundness(contour, area)

    # calculates cii as per Filippi-Chiela et al, 2012
    ii = (0.9 * aspect) - (0.87 * area_box) + (0.96 * radius_ratio) + (0.92 * roundness)

    # getting current contours' perimeter
    perimeter = get_contour_perimeter(contour)

    # getting current contours' solidity and convexity
    solidity, convexity = get_contour_hull_feats(contour, area)

    # getting current contours' number of protrusions and deepest concavity
    protrusions, max_defect_depth = get_contour_defect_feats(contour, area)

    # getting current contours' inscribed circle radius and inscribed/enclosing radii ratio
    inscribed_radius, inscribed_ratio = get_contour_radii_feats(contour)

    # getting current contours' max and min Feret diameters
    feret_max, feret_min = get_contour_feret_diameters(contour)

    # getting current contours' ellipse major and minor axes
    major_axis, minor_axis = get_contour_ellipse_axes(contour)

    # getting current contours' radius coefficient of variation
    radius_cv = get_contour_radius_cv(contour, (centroid_x, centroid_y))

    # now moving to organizing them into a dictionary
    morpho_dict = {'image_name': mask_name,
                    'index': int(pixel_int),
                    'cx_coords': centroid_x,
                    'cy_coords': centroid_y,
                    'area': area,
                    'area_box': area_box,
                    'radius_ratio': radius_ratio,
                    'aspect': aspect,
                    'eccentricity': eccentricity,
                    'roundness': roundness,
                    'ii': ii,
                    'perimeter': perimeter,
                    'solidity': solidity,
                    'convexity': convexity,
                    'protrusions': protrusions,
                    'max_defect_depth': max_defect_depth,
                    'inscribed_radius': inscribed_radius,
                    'inscribed_ratio': inscribed_ratio,
                    'feret_max': feret_max,
                    'feret_min': feret_min,
                    'major_axis': major_axis,
                    'minor_axis': minor_axis,
                    'radius_cv': radius_cv,
                    'contour': [contour],
                    }
    return morpho_dict
