import { Outlet } from "react-router-dom";
import LightRays from "../components/particles";
import BottomBar from "../components/bottomin";
function LayoutBg() {
  return (
    <div className="relative min-h-screen bg-[#DAFDBA]">
      <div className="absolute inset-0 z-0">
        <LightRays
          raysOrigin="top-center"
          raysColor="#DAFDBA"
          raysSpeed={1}
          lightSpread={0.3}
          rayLength={2}
          followMouse
          mouseInfluence={0.2}
        />
      </div>
      <BottomBar />
      <main className="relative z-10">
        <Outlet />
      </main>
    </div>
  );
}

export default LayoutBg;
