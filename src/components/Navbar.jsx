import { Link } from "react-router-dom";

function Navbar() {
  return (
    <nav className="relative z-20 bg-linear-to-r from-[#45C4B0] to-[#9AEBA3] p-4">
      <div className="container mx-auto flex justify-between text-[#012030] font-semibold">
        <span className="font-bold">BrandLogo</span>
        <div className="flex gap-6">
          <Link to="/">Home</Link>
          <Link to="/about">About</Link>
          <Link to="/login">Login</Link>
        </div>
      </div>
    </nav>
  );

}

export default Navbar;
