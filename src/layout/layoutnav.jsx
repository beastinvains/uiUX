import { Outlet } from "react-router-dom";
import Navbar from "../components/Navbar";

function LayoutNavbar() {
  return (
    <>
      <Navbar />
      <Outlet />
    </>
  );
}

export default LayoutNavbar;
