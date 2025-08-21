#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 15:45:53 2025

@author: dx1
"""

#
# Copyright (c) 2024 Oak Ridge National Laboratory.
#
# This file is part of Myna. For details, see the top-level license
# at https://github.com/ORNL-MDF/Myna/LICENSE.md.
#
# License: 3-clause BSD, see https://opensource.org/licenses/BSD-3-Clause.
#
# Dylan Miley edit for personal use

import numpy as np
import pandas as pd
from vtk.util.numpy_support import vtk_to_numpy
from vtk import vtkDataSetReader
import vtk
import matplotlib.pyplot as plt

def grain_id_reader(grain_id_file):
    """Returns the VTK reader for the grain ID file

    Args:
        grain_id_file: path to grain ID file output by an ExaCA simulation

    Returns:
        vtkDatasetReader
    """
#    reader = vtk.vtkXMLImageDataReader()
    reader = vtkDataSetReader()
    reader.SetFileName(grain_id_file)
    reader.ReadAllScalarsOn()
    reader.Update()

    return reader


def vtk_structure_points_locs(structured_points):
    """Returns arrays of x, y, and z coordinates for all points

    Args:
        structured_points: vtkStructuredPoints object

    Returns:
        x: x-coordinates as a numpy array
        y: y-coordinates as a numpy array
        z: z-coordinates as a numpy array
    """

    # Get dimensions, origin, and spacing
    dims = structured_points.GetDimensions()
    origin = structured_points.GetOrigin()
    spacing = structured_points.GetSpacing()

    # Generate the coordinates based on dimensions, origin, and spacing
    xs = np.linspace(origin[0], origin[0] + (dims[0] - 1) * spacing[0], dims[0])
    ys = np.linspace(origin[1], origin[1] + (dims[1] - 1) * spacing[1], dims[1])
    zs = np.linspace(origin[2], origin[2] + (dims[2] - 1) * spacing[2], dims[2])

    # Create meshgrid for the structured points and flatten
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    df_points = pd.DataFrame(
        {
            "x": X.flatten(),
            "y": Y.flatten(),
            "z": Z.flatten(),
        }
    )
    df_points.sort_values(by=["z", "y", "x"], inplace=True)
    x = df_points["x"].to_numpy()
    y = df_points["y"].to_numpy()
    z = df_points["z"].to_numpy()

    return [x, y, z]


def vtk_unstructured_grid_locs(unstructured_grid):
    """Returns arrays of x, y, and z coordinates for all points

    Args:
        unstructured_grid: vtkUnstructuredGrid object

    Returns:
        x: x-coordinates as a numpy array
        y: y-coordinates as a numpy array
        z: z-coordinates as a numpy array
    """

    # Extract points
    points_vtk = unstructured_grid.GetPoints().GetData()

    # Convert VTK points to a NumPy array
    points_np = vtk_to_numpy(points_vtk)

    # Split into X, Y, and Z arrays
    x = points_np[:, 0]
    y = points_np[:, 1]
    z = points_np[:, 2]

    return [x, y, z]


if __name__ == '__main__':
    ### NOTE: this dataset is 401 x 401 voxels per slice
    fp = '/Users/dx1/Research/microstructure_data/'
    
    file = fp + 'r1_P22_grainid_rgbz.vti'
    #file = fp + 'TestMicrostructures/MicrostructureD.vtk'
    
    vtk_reader = grain_id_reader(file)
    structured_points = vtk_reader.GetOutput()
    x, y, z = vtk_structure_points_locs(structured_points)
    n = len(x)
    xyz = np.zeros((n,3))
    xyz[:,0] = x
    xyz[:,1] = y
    xyz[:,2] = z
    gids = np.array(structured_points.GetPointData()[0])
    
    ### extracting the side length and number of slices
    c = 0
    for i in range(n):
        if xyz[0,0] != xyz[i,0]:
            c+=1
    l  = int(n/(n - c))
    sl = int(n/l**2)
    
    slices = np.zeros((sl,l,l))
    c = 0
    for i in range(sl):
        for j in range(l):
            for k in range(l):
                slices[i,j,k] = gids[c]
                c+=1
                
    for i in range(20):
        plt.figure()
        plt.imshow(slices[i*10])
        plt.show()
    
    np.save(fp + '/TestMicrostructures/micro_D.npy', slices)

    #np.save(fp + '/TestMicrostructures/micro_D.npy', slices)
