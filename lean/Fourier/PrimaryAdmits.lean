import Fourier.PrimaryPorts

/-!
# Signed hypotheses of both rectangle ports

The real word supplies one horizontal row per physical piece. Each
virtual step supplies an entire normalized vertical column, possibly
of length zero. The two starting tableaux are independent.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Contents Young Young.Cut Young.Cut.Panel Young.StripSeed Young.SignedInduction
open RectangleSchedule RectangleSchedule.Geometry Carrier.Circuit Equiv Strip

variable {N a c q : ℕ} {B : Shape N} {D : YoungDiagram} {xs : List ℕ}

def pointStart (D : YoungDiagram) : Fill D := Reading.seed .horizontal ⟨D,rfl⟩

theorem wave_based (V : Series N q) : Based (pointStart (V.D 0))
    (V.wave (anchor (V.D 0)) : Tableau B → ℂ) := by
  intro U nz
  have lo : (V.D 0).card ≤ N := (V.mono (Nat.zero_le _) le_rfl).trans_eq V.final
  have h := right_ne_zero_of_mul nz
  rw [origin_eq _ _ lo,anchor,singleRoot] at h
  split at h
  next e =>
    have he : take U lo = ⟨_,pointStart (V.D 0)⟩ := eq_of_heq (Sigma.mk.inj e).2
    have pre := take_extends U lo
    rw [he] at pre
    exact pre
  next => contradiction

theorem pack_based (V : Series N q) (T : Fill D) {u : Tableau B → ℂ} (base : Based T u)
    (l : Label N) (nz : pack V B (anchor (V.D 0)) u l ≠ 0) :
    Extends T l.2.1 ∧ Extends (pointStart (V.D 0)) l.2.2 := by
  obtain ⟨C,X,Y⟩ := l
  by_cases e : C = B
  · subst C
    simp only [pack,Series.seed,payload] at nz
    exact ⟨base X (left_ne_zero_of_mul nz),wave_based V Y (right_ne_zero_of_mul nz)⟩
  · simp [pack,Series.seed,payload,e] at nz

theorem negative_swap (V : Series N q) (neg : ∀ i < q, V.sign i = .vertical)
    (z : SignedInduction.Path N → ℂ) (f : Root) {m : ℕ} (hm : m < q)
    (i j : Fin N) (lo : V.cut m ≤ i.val) (hi : j.val < V.cut (m+1)) (adj : i.val+1 = j.val) :
    Young.Cut.right (swap i j) (V.seed f z) = (Orientation.vertical.phase : ℂ) • V.seed f z := by
  obtain ⟨x,rfl⟩ := V.contains ⟨m,hm⟩ i lo (by dsimp only;omega)
  obtain ⟨y,rfl⟩ := V.contains ⟨m,hm⟩ j (by dsimp only;omega) hi
  have ne : x ≠ y := by rintro rfl; omega
  rw [← Interval.embed_swap,V.seed_right,neg _ hm]
  simp [Orientation.character,Perm.sign_swap ne,Orientation.phase]

theorem pack_admits (V : Series N q) (neg : ∀ i < q, V.sign i = .vertical)
    (T : Fill D) {u : Tableau B → ℂ} (base : Based T u)
    (h : Chain (young B) .horizontal u D.card xs c) :
    Admits (joint V D xs) xs.length q T (pointStart (V.D 0)) (pack V B (anchor (V.D 0)) u) := by
  refine ⟨pack_based V T base,?_,?_⟩
  · intro m hm i j lo hi adj
    rw [joint_row V D xs hm.le] at lo
    rw [joint_row V D xs hm,List.take_succ_eq_append_getElem hm,List.sum_append,
      List.sum_singleton,← Nat.add_assoc] at hi
    have eq := positive_swap (h.element hm) (l := i) (r := j) lo (by omega) (by omega) hi
    rw [pack_motion,eq]
    change _ = ((Orientation.horizontal.phase : ℂ) • _)
    rw [Orientation.phase,Complex.ofReal_one,one_smul]
  · intro m hm i j lo hi adj
    rw [joint_col V D xs hm.le] at lo
    rw [joint_col V D xs hm] at hi
    exact negative_swap V neg _ _ hm i j lo hi adj

end Fourier.Primary
