"""Six-axis station keeping for the six-thruster vehicle.

Design: docs/stabilization-controls.md. Units are SI and radians inside this
package. Body axes are X forward, Y starboard, Z down. The wall frame has its
origin where the front wall, the left wall and the floor meet, with the same
axis directions as the body at heading 0, so the vehicle sits at negative x,
positive y and negative z.
"""
