from lxml import etree

from omega_prime import MapOdr

OPEN_DRIVE = """<OpenDRIVE>
  <header/>
  <road id="1">
    <elevationProfile><elevation s="0" a="10" b="1" c="2" d="3"/></elevationProfile>
    <lateralProfile>
      <superelevation s="0" a="1" b="2" c="3" d="4"/>
      <crossfall s="0" side="both" a="1" b="2" c="3" d="4"/>
      <shape s="0" t="0" a="1" b="2" c="3" d="4"/>
    </lateralProfile>
  </road>
</OpenDRIVE>"""


def test_flatten_elevation_zeros_all_surface_polynomials():
    map_odr = MapOdr.create(OPEN_DRIVE, name="test")
    map_odr.flatten_elevation()
    root = etree.fromstring(map_odr.odr_xml.encode())
    elements = root.xpath(
        "//*[local-name()='elevation' or local-name()='superelevation' "
        "or local-name()='crossfall' or local-name()='shape']"
    )

    assert len(elements) == 4
    assert all(element.get(name) == "0" for element in elements for name in ("a", "b", "c", "d"))
    assert elements[2].get("side") == "both"
    assert elements[3].get("t") == "0"
    assert map_odr._xodr_map is None
    assert map_odr._lanes is None
    assert map_odr._lane_boundaries is None
