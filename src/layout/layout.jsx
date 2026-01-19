import { Outlet } from "react-router-dom";
import Navbar from "../components/Navbar";


function LayoutFull() {
  return (
    <div className="relative min-h-screen ">
<div  className=" inset-0 z-0 bg-amber-50/20  absolute ">

</div>

      <Navbar />

      <main className="relative z-10">
        <Outlet />
      </main>
    </div>
  );
}

export default LayoutFull;
