template <typename Real>
bool isSameSign(Real a, Real b) {
  return (a > 0 && b > 0) || (a < 0 && b < 0);
}