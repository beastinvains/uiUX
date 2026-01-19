import { Outlet } from "react-router-dom";
import BottomBar from "../components/bottomin";
function LayoutBg() {
  return (
    <div className="relative min-h-screen ">

<div className=" inset-0 z-0 bg-amber-50/20  absolute ">

</div>
      <BottomBar />
      <main className="relative z-10">
        <Outlet />
      </main>
    </div>
  );
}

export default LayoutBg;
