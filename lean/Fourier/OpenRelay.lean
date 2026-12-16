import Fourier.OpenFuture

/-!
# Signed testing through the physical insertion history

Moving an old-letter permutation through row placements shifts its
domain by the number of old row slots. Thus the final character
projector tests the initial strip only in its signed subspace. This
lets us replace a chosen orbit representative by ordinary deletion
masks with the exact square-root normalization.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.Young.SignedInduction.Stream
open Equiv

variable {n h M k m : ℕ} (d : Stream n h M)

theorem perm_mul_left (p g : GroupN n) (t : ℕ) (ht : t ≤ h) :
    d.perm (p * g) t ht = Prefix.embed p t * d.perm g t ht := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [perm,perm,ih (by omega),Prefix.embed]
    unfold extend
    split <;> simp only [fixLast_mul,mul_assoc]

end Fourier.Young.SignedInduction.Stream

namespace Fourier.DiagramWindow.InputStrip.Placement
open Equiv Young Young.SignedInduction

variable {n h M k m : ℕ}


private theorem prefix_swap (i j : Fin n) (h : ℕ) :
    Prefix.embed (swap i j) h = swap (i.castAdd h) (j.castAdd h) := by
  induction h with
  | zero => rfl
  | succ h ih => rw [Prefix.embed,ih,fixLast_swap]; rfl

theorem run_swap (start : m ≤ n) (len : M = m+k) (p : Placement k h)
    (g : GroupN n) (i j : Fin n) (li : m ≤ i.val) (lj : m ≤ j.val)
    (a b : Fin (n+h)) (ea : a.val = i.val+k) (eb : b.val = j.val+k) :
    run start len (g * swap i j) p = run start len g p * swap a b := by
  let d := flow start len p
  have he : d.r 0 = m := by simp [d,flow]
  have ha := d.perm_suffix g i (he ▸ li) h le_rfl a (by rw [he,d.finish];omega)
  have hb := d.perm_suffix g j (he ▸ lj) h le_rfl b (by rw [he,d.finish];omega)
  change d.perm (g * swap i j) h le_rfl = d.perm g h le_rfl * swap a b
  rw [mul_swap_eq_swap_mul,d.perm_mul_left,prefix_swap,mul_swap_eq_swap_mul _ a b,ha,hb]

end Fourier.DiagramWindow.InputStrip.Placement

namespace Fourier.DiagramWindow.Law
open Equiv Young Young.SignedInduction Strip InputStrip
variable {n m M k h : ℕ} {s : Orientation}

/-- Character on the pending part of the source, tested on adjacent
generators. No assumptions are needed about the first `m` names. -/
def Signed (s : Orientation) (m : ℕ) (F : GroupN n → ℂ) : Prop :=
  ∀ (p : GroupN n) (i j : Fin n), m ≤ i.val → i.val+1 = j.val →
    F (p * swap i j) = (s.phase : ℂ) * F p

theorem Signed.back {F : GroupN (n+h) → ℂ} (sg : Signed s M F)
    (start : m ≤ n) (len : M = m+k) (p : Placement k h) :
    Signed s m (fun g => F (Placement.run start len g p)) := by
  intro g i j lo adj
  have kh : k ≤ h := by
    have inj := Fintype.card_le_of_injective p.slot p.slot_mono.injective
    simpa using inj
  let a : Fin (n+h) := ⟨i.val+k,by omega⟩
  let b : Fin (n+h) := ⟨j.val+k,by omega⟩
  dsimp only
  rw [Placement.run_swap start len p g i j lo (by omega) a b rfl rfl]
  exact sg _ a b (by dsimp [a];omega) (by dsimp [a,b];omega)


private theorem phase_mul (s : Orientation) (p : GroupN k) (i j : Fin k) (ne : i ≠ j) :
    s.character (swap i j * p) = s.phase * s.character p ∧
      s.character (p * swap i j) = s.phase * s.character p := by
  cases s <;> simp [Orientation.character,Orientation.phase,Perm.sign_swap ne]

private theorem read_rename (g : GroupN (m+k)) (p : GroupN k) :
    Cut.readMask (M := m) (r := k) rfl (g * (Cut.tailBand m k).embed p) =
      Cut.rename ((Cut.tailBand m k).embed p) (Cut.readMask rfl g) := by
  obtain ⟨⟨a,t⟩,rfl⟩ := (Cut.pack m k).surjective g
  rw [← Cut.pack_rename (Cut.tail_fixed p)]
  simp [Cut.readMask,Stream.recast]

private theorem rename_mul (p q : GroupN k) (a : Cut.Mask m k) :
    Cut.rename ((Cut.tailBand m k).embed p)
      (Cut.rename ((Cut.tailBand m k).embed q) a) =
      Cut.rename ((Cut.tailBand m k).embed (q*p)) a := by
  apply Cut.base_injective
  rw [Cut.base_rename (Cut.tail_fixed p),Cut.base_rename (Cut.tail_fixed q),
    Cut.base_rename (Cut.tail_fixed (q*p)),map_mul,mul_assoc]

private theorem assignment_swap (s : Orientation) (i j : Fin k) (ne : i ≠ j)
    (a b : Cut.Mask m k) :
    Cut.assignment s (Cut.rename ((Cut.tailBand m k).embed (swap i j)) a) b =
      s.phase * Cut.assignment s a b := by
  unfold Cut.assignment
  conv_lhs => rw [← Equiv.sum_comp (Equiv.mulLeft (swap i j))]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  simp only [Equiv.coe_mulLeft,rename_mul,← mul_assoc,swap_mul_self,one_mul,
    (phase_mul s p i j ne).1]
  split <;> ring

theorem signed_mask (eq : n = m+k) (s : Orientation) (b : Cut.Mask m k) :
    Signed s m (fun g => (Cut.assignment s (Cut.readMask eq g) b : ℂ)) := by
  subst n
  intro g i j lo adj
  let a : Fin k := ⟨i.val-m,by omega⟩
  let d : Fin k := ⟨j.val-m,by omega⟩
  have e : swap i j = (Cut.tailBand m k).embed (swap a d) := by
    rw [Interval.embed_swap]
    congr 1 <;> apply Fin.ext <;> simp only [Cut.tailBand,StripSeed.band,a,d] <;> omega
  have ne : a ≠ d := by simp only [ne_eq,Fin.ext_iff,a,d];omega
  dsimp only
  rw [e,read_rename,assignment_swap _ _ _ ne,Complex.ofReal_mul]


theorem Signed.permute {F : GroupN (m+k) → ℂ} (sg : Signed s m F)
    (g : GroupN (m+k)) (p : GroupN k) :
    F (g * (Cut.tailBand m k).embed p) = (s.character p : ℂ) * F g := by
  induction p using PermLift.induction with
  | one => cases s <;> simp [Orientation.character]
  | step p i j adj ih =>
    have h := sg (g * (Cut.tailBand m k).embed p) _ _ (Cut.tail_late i)
      ((Cut.tailBand m k).adj i j adj)
    rw [map_mul,Interval.embed_swap,← mul_assoc,h,ih,
      (phase_mul s p i j (by omega)).2,Complex.ofReal_mul,mul_assoc]

def root (k : ℕ) : ℂ := Real.sqrt (k.factorial : ℝ)

theorem root_ne (k : ℕ) : root k ≠ 0 := by
  unfold root
  exact Complex.ofReal_ne_zero.mpr (by positivity)

theorem root_sq (k : ℕ) : root k * root k = (k.factorial : ℂ) := by
  rw [root,← Complex.ofReal_mul,← sq,Real.sq_sqrt (by positivity),Complex.ofReal_natCast]

theorem Signed.evaluate {F : GroupN (m+k) → ℂ} (sg : Signed s m F) (a : Cut.Mask m k) :
    (∑ b, (Cut.assignment s a b : ℂ) * F (Cut.base b)) = root k * F (Cut.base a) := by
  simp only [Cut.assignment,Complex.ofReal_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  have eq (p : GroupN k) :
      (∑ b : Cut.Mask m k, ((if Cut.rename ((Cut.tailBand m k).embed p) a = b
        then s.character p / Real.sqrt (k.factorial : ℝ) else 0 : ℝ) : ℂ) *
          F (Cut.base b)) = F (Cut.base a) / root k := by
    have ch : (s.character p : ℂ) * (s.character p : ℂ) = 1 := by
      have e : s.character p = s.character p⁻¹ := by cases s <;> simp [Orientation.character]
      rw [← Complex.ofReal_mul,← Complex.ofReal_one]
      exact congrArg Complex.ofReal ((congrArg (s.character p * ·) e).trans (Cut.character_cancel s p))
    simp only [apply_ite Complex.ofReal,Complex.ofReal_zero,ite_mul,zero_mul,
      Finset.sum_ite_eq,Finset.mem_univ,if_true,Cut.base_rename (Cut.tail_fixed p),
      sg.permute,Complex.ofReal_div]
    change (_ / root k) * (_ * _) = _
    rw [div_mul_eq_mul_div,← mul_assoc,ch,one_mul]
  simp_rw [eq]
  simp only [Finset.sum_const,Finset.card_univ,GroupN,Fintype.card_perm,Fintype.card_fin,
    nsmul_eq_mul,← root_sq]
  field_simp [root_ne]


open Contents

theorem Signed.test {F : GroupN (m+k) → ℂ} (sg : Signed s m F) {A : Shape m}
    (u : ColumnInput A (m+k)) (P Q : Tableau A) :
    u.test P F =
      ∑ a, u.prepare rfl s Q a ⟨A,P,Q⟩ * (F (Cut.base a) / root k) := by
  simp only [ColumnInput.prepare,Finset.sum_apply,Cut.signedInput,Cut.atRight,
    ↓reduceDIte,↓reduceIte,Finset.sum_mul,ColumnInput.test]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have e := sg.evaluate (Cut.readMask rfl (u.perm i))
  rw [Cut.base_readMask rfl _ (u.sorted i)] at e
  calc
    _ = (∑ a, (Cut.assignment s (Cut.readMask rfl (u.perm i)) a : ℂ) * F (Cut.base a)) *
          (u.amp i P / root k) := by
        rw [e]
        change _ = root k * F (u.perm i) * _
        field_simp [root_ne]
    _ = _ := by
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun _ _ => by ring

end Fourier.DiagramWindow.Law


namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open Young Strip Contents DiagramWindow InputStrip Edge
variable {n m k i j q r : ℕ} {g : Geometry}
  (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

/-- The direct route on a fixed corner permutation. Each matched row
inserts one star with its signed normalized amplitude. -/
def route (p : GroupN x.live.card) (i : ℕ) (hi : i ≤ r) : Law (x.count i) :=
  x.placements hj (fun F => F p) i hi

theorem signed_route (hi : i ≤ r) {F : GroupN (x.count i) → ℂ}
    {d : Orientation} (h : Law.Signed d (x.old i).card F) :
    Law.Signed d (x.old 0).card (fun p => x.route hj p i hi F) := by
  induction i with
  | zero => exact h
  | succ i ih =>
    intro p a b lo adj
    simp only [route,placements,Law.push,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro t _
    have e := ih (Nat.le_of_lt hi) (h.back (x.fit hj (Nat.le_of_lt hi)) (x.oldLen hi) t) p a b lo adj
    dsimp only [route] at e
    rw [e]
    ring

theorem route_test (hi : i ≤ r) (u : x.Corner) (P : Tableau (x.oldShape 0))
    (F : GroupN (x.count i) → ℂ) :
    x.placements hj (u.test P) i hi F = u.test P (fun p => x.route hj p i hi F) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    simp only [route,placements,Law.push,ih (Nat.le_of_lt hi),ColumnInput.test,
      Finset.mul_sum,Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro t _
    apply Finset.sum_congr rfl
    intro a _
    ring

/-- The kernel connecting consecutive reduced masks to the full column.
The initial permutation is the ordered representative of an arbitrary
deletion mask. No choice of strip representative appears. -/
def place (p : GroupN x.live.card) (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :=
  Law.mask (x.length_eq s hj) (g.sign (col j)) (x.route hj p r le_rfl) b

theorem signed_place (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    Law.Signed (g.sign (col j)) (x.old 0).card (fun p => x.place s hj p b) :=
  x.signed_route hj le_rfl (Law.signed_mask (x.length_eq s hj) _ b)


/-- Width of the unmatched part of the pending column. -/
def widthOld := x.live.card - (x.old 0).card

include hj in
theorem widthOld_eq : x.live.card = (x.old 0).card + x.widthOld :=
  (Nat.add_sub_of_le (x.start hj)).symm

/-- All endpoint dependence lies in the reduced column. -/
def innerMask (z : Root) (P : Tableau (x.oldShape 0))
    (a : Young.Cut.Mask (x.old 0).card x.widthOld) : ℂ :=
  Law.mask (x.widthOld_eq hj) (g.sign (col j)) ((x.liftRoot hj z).test P) a

def shuffle (a : Young.Cut.Mask (x.old 0).card x.widthOld)
    (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) : ℂ :=
  x.place s hj (SignedInduction.Stream.recast (x.widthOld_eq hj).symm (Young.Cut.base a)) b /
    Law.root x.widthOld

private theorem split_test {A : Shape m} (u : ColumnInput A n) (e : n = m+k)
    (P : Tableau A) (d : Orientation) (F : GroupN n → ℂ) (h : Law.Signed d m F) :
    u.test P F =
      ∑ a : Young.Cut.Mask m k, Law.mask e d (u.test P) a *
        (F (SignedInduction.Stream.recast e.symm (Young.Cut.base a)) / Law.root k) := by
  subst n
  rw [h.test u P P]
  simp [Law.mask,ColumnInput.test,ColumnInput.prepare,Young.Cut.signedInput,
    Young.Cut.atRight,SignedInduction.Stream.recast,Finset.sum_apply]

theorem assign_split (z : Root) (P : Tableau (x.oldShape 0))
    (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    x.assignAt s hj z ⟨_,⟨_,P⟩⟩ b =
      ∑ a, x.innerMask hj z P a * x.shuffle s hj a b := by
  simp only [assignAt,baseLaw,lookupLaw,↓reduceDIte,Law.mask]
  rw [route_test]
  exact split_test _ (x.widthOld_eq hj) P _ _ (x.signed_place s hj b)

end Fourier.RectangleSchedule.Geometry.ColumnStart
