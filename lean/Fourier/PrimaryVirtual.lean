import Fourier.PrimaryRounded
import Fourier.SecondarySigned

/-!
# Exact horizontal action for arbitrary signed input words

The virtual left tableau is initialized independently of the physical
wavefunction. Intertwining restores it without measuring the intermediate
Young diagram. Its adjoint removes the seed with unit scalar.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Primary
open Young Young.Cut Young.Cut.Panel Contents Carrier.Circuit Layout
open RectangleSchedule.Geometry

variable {N n k l b : ℕ} {xs ys : List ℕ}

def payload (B : Shape N) (u : Tableau B → ℂ) (v : SignedInduction.Path N) :=
  if h : v.1 = B then u (h ▸ v.2) else 0

def pack (V : Series N l) (B : Shape N) (w : Root) (u : Tableau B → ℂ) :=
  V.seed w (payload B u)

def unpack (V : Series N l) (B : Shape N) (w : Root) (z : Label N → ℂ) (T : Tableau B) :=
  ∑ Y : Tableau B, conj (V.wave w Y) * z ⟨B,T,Y⟩

theorem pack_motion (V : Series N l) (B : Shape N) (w : Root)
    (p : GroupN N) (u : Tableau B → ℂ) :
    left p (pack V B w u) = pack V B w (young B p u) := by
  funext v
  rcases v with ⟨C,T,Y⟩
  by_cases e : C = B
  · subst C
    change left p (pack V B w u) ⟨B,T,Y⟩ = pack V B w (acts B p u) ⟨B,T,Y⟩
    simp [Cut.left,pack,Series.seed,payload,acts,Finset.sum_mul,mul_assoc]
  · simp [Cut.left,pack,Series.seed,payload,e]

theorem unpack_pack (V : Series N l) (B : Shape N) (w : Root)
    (tip : B.val = V.D l) (unit : rootDot (V.D 0) w w = 1) (u : Tableau B → ℂ) :
    unpack V B w (pack V B w u) = u := by
  funext T
  have e : (∑ Y : Tableau B, conj (V.wave w Y) * V.wave w Y) = 1 :=
    (chain_inner (g := V.g) (F := V.D) (B := B) w w V.valid tip).trans unit
  calc
    _ = u T * (∑ Y : Tableau B, conj (V.wave w Y) * V.wave w Y) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun Y _ => by
        simp [pack,Series.seed,payload,mul_left_comm]
    _ = _ := by rw [e,mul_one]

theorem pack_horizontal (V : Series N l) (B : Shape N) (w : Root)
    {a c : ℕ} {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u a xs c) :
    Horizontal (labels N a xs) (pack V B w u) := by
  intro r i hi j hj
  rw [mem_run] at hi hj
  rw [pack_motion,h.positive (young_law _) i j (congrArg Fin.val (hi.trans hj.symm))]

section Split
variable (V : Series (n+k) l) (start : V.cut 0 = n)
  (B : Shape (n+k)) (w : Root) (P : Plan (n+k))

def splitHorizontal (xs ys : List ℕ) (b : ℕ) (u : Tableau B → ℂ) :=
  let L := labels (n+k) P.a (xs ++ ys)
  let D := Aligned.routed P P L
  let F := V.colors start
  if h : Aligned P P L then
    unpack V B w (suffix n k
      (F.write D (F.closed h.bands (Aligned.reorder P P L) b (F.read L (pack V B w u)))))
  else u

theorem splitHorizontal_exact (tip : B.val = V.D l) (neg : ∀ i < l, V.sign i = .vertical)
    (unit : rootDot (V.D 0) w w = 1) (sch : Schedule b)
    (x : P.x ≤ Layout.w b) (y : P.y ≤ Layout.w b) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .horizontal u P.a (xs ++ ys) P.c) :
    splitHorizontal V start B w P xs ys b u = young B P.perm u := by
  have align := aligned P hx hy
  have pos := pack_horizontal V B w h
  have alt := V.alternating start neg w (payload B u)
  have out := align.monotone (monotone _ _ _)
  rw [splitHorizontal,dif_pos align,Colors.closed_eq _ _ _ sch x y,
    Colors.cancel_compressed _ _ _ pos alt out,pack_motion,unpack_pack V B w tip unit]

end Split
end Fourier.Primary
