import { Link } from "react-router-dom";
import { FaRegCopyright } from "react-icons/fa";

function BottomBar() {
  return (
    <nav className="fixed bottom-0 left-0 w-full z-20 bg-gradient-to-r from-[#45C4B0] to-[#9AEBA3] p-4 shadow-lg">
      <div className="container mx-auto flex text-[#012030] font-semibold">
        <FaRegCopyright className="size-5 mt-1 px-1" />
        <p className="font-light">2026 MED. All rights reserved.</p>
      </div>
    </nav>
  );
}

export default BottomBar;
