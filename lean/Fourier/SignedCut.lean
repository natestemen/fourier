import Fourier.VirtualCut

/-!
# Characters at a virtual cut

An eigencondition on the second tableau becomes a concrete phase rule
for relabeling pending columns. The corresponding left action is still
the rank action. In particular an oppositely signed pair of runs cannot
have two pending hits in common. This calculation takes place on the
full two-index transform, before any signed compression.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents Equiv

variable {n k : ℕ}

def Tail (n k : ℕ) (b : GroupN (n+k)) : Prop := ∀ i : Fin n, b (i.castAdd k) = i.castAdd k

def rename (b : GroupN (n+k)) (a : Mask n k) : Mask n k :=
  ((pack n k).symm (base a * b)).1

theorem base_rename {b : GroupN (n+k)} (hb : Tail n k b) (a : Mask n k) :
    base (rename b a) = base a * b := by
  let p := ((pack n k).symm (base a * b)).2
  have e : pack n k (rename b a,p) = base a * b := (pack n k).apply_symm_apply _
  have hs (i : Fin n) : slot (rename b a) (p i) = slot a i := by
    rw [← active, e, Perm.mul_apply, hb]
    rfl
  have mono : StrictMono p := by
    intro i j h
    apply (slots_increasing (rename b a)).lt_iff_lt.mp
    rw [hs, hs]
    exact slots_increasing a h
  have hp : p = 1 := Equiv.ext fun i => le_antisymm (mono.le_id i) (mono.id_le i)
  rw [hp] at e
  exact e

theorem pack_rename {b : GroupN (n+k)} (hb : Tail n k b) (a : Mask n k) (p : GroupN n) :
    pack n k (rename b a,p) = pack n k (a,p) * b := by
  have commute : b * Prefix.embed p k = Prefix.embed p k * b := by
    apply Equiv.ext
    intro i
    rw [Perm.mul_apply, Perm.mul_apply]
    by_cases hi : i.val < n
    · let j : Fin n := ⟨i.val,hi⟩
      have eq : i = j.castAdd k := rfl
      rw [eq, hb, Prefix.embed_cast, hb]
    · have hbi : n ≤ (b i).val := by
        by_contra! h
        let j : Fin n := ⟨(b i).val,h⟩
        have ej : b i = j.castAdd k := rfl
        have ij := b.injective (ej.trans (hb j).symm)
        exact hi (ij.symm ▸ (show (j.castAdd k).val < n from j.isLt))
      rw [Prefix.embed_suffix _ _ (le_of_not_gt hi), Prefix.embed_suffix _ _ hbi]
  rw [pack_mul, base_rename hb, pack_mul a, mul_assoc, commute, mul_assoc]

def right (b : GroupN n) (z : Label n → ℂ) (l : Label n) : ℂ :=
  ∑ T : Tableau l.1, ((representation n).rep l.1 b l.2.2 T : ℂ) * z ⟨l.1,l.2.1,T⟩

theorem fourier_right (b : GroupN n) (x : GroupN n → ℂ) :
    fourier n (fun p => x (p * b)) = right b (fourier n x) := by
  funext l
  obtain ⟨μ,P,Q⟩ := l
  have e : (fun p => x (p * b)) = x ∘ (route 1 b).symm := by
    funext p
    obtain ⟨q,rfl⟩ := (route 1 b).surjective p
    rw [Function.comp_apply, Equiv.symm_apply_apply]
    simp [route_apply]
  rw [e, covariance]
  simp [right, (representation _).one, Matrix.one_apply, apply_ite Complex.ofReal,
    ite_mul]

theorem reverse_eq (z : Label (n+k) → ℂ) :
    reverse n k z = front n k ((fourier (n+k)).symm z) := by
  obtain ⟨x,rfl⟩ := (fourier (n+k)).surjective z
  rw [LinearEquiv.symm_apply_apply, ← factorization, reverse_suffix]

theorem reverse_right {b : GroupN (n+k)} (hb : Tail n k b) (z : Label (n+k) → ℂ)
    (a : Mask n k) :
    reverse n k z (rename b a) = reverse n k (right b z) a := by
  obtain ⟨x,rfl⟩ := (fourier (n+k)).surjective z
  rw [← fourier_right, reverse_eq, reverse_eq, LinearEquiv.symm_apply_apply,
    LinearEquiv.symm_apply_apply, front_apply, front_apply]
  simp_rw [pack_rename hb]

/-- The signed relabeling rule comes from the original Young eigenvector. -/
theorem character {b : GroupN (n+k)} (hb : Tail n k b) {z : Label (n+k) → ℂ}
    {c : ℂ} (hc : right b z = c • z) (a : Mask n k) :
    reverse n k z (rename b a) = c • reverse n k z a := by
  rw [reverse_right hb, hc, reverse_eq, reverse_eq, map_smul, map_smul]
  rfl

theorem acted_reverse (g : GroupN (n+k)) (z : Label (n+k) → ℂ) :
    reverse n k (left g z) = action g (reverse n k z) := by
  rw [← cancel (n := n) (k := k), reverse_suffix]

theorem commute (g b : GroupN n) (z : Label n → ℂ) :
    right b (left g z) = left g (right b z) := by
  obtain ⟨x,rfl⟩ := (fourier n).surjective z
  rw [← fourier_left, ← fourier_right, ← fourier_right, ← fourier_left]
  simp only [mul_assoc]

/-- At a chosen representative of the moved matching, multiply by its
pending character and apply the forward active-rank action. -/
theorem transported {b : GroupN (n+k)} (hb : Tail n k b) {z : Label (n+k) → ℂ}
    {c : ℂ} (hc : right b z = c • z) (g : GroupN (n+k)) (a : Mask n k) :
    reverse n k (left g z) (rename b (move g a)) =
      c • left (rank g a) (reverse n k z a) := by
  have he : right b (left g z) = c • left g z := by
    rw [commute, hc]
    funext l
    simp only [left, Pi.smul_apply, smul_eq_mul, Finset.mul_sum, mul_left_comm c]
  rw [character hb he, acted_reverse, action_at]

/-- If the same transposition is trivial on one side and alternating
on the other, the corresponding matching has zero amplitude. -/
theorem opposite_zero {b : GroupN (n+k)} (hb : Tail n k b) {z : Label (n+k) → ℂ}
    (neg : right b z = (-1 : ℂ) • z) (a : Mask n k) {g : GroupN (n+k)}
    (link : g * base a = base a * b) (pos : left g z = z) :
    reverse n k z a = 0 := by
  have hm : (move g a, rank g a) = (rename b a, (1 : GroupN n)) :=
    (pack n k).injective ((decompose g a).trans (link.trans (base_rename hb a).symm))
  obtain ⟨hm,hr⟩ := Prod.mk.inj hm
  have ha := action_at g (reverse n k z) a
  rw [← acted_reverse, pos, hm, hr, character hb neg] at ha
  have e : left (1 : GroupN n) (reverse n k z a) = reverse n k z a := by
    obtain ⟨y,hy⟩ := (fourier n).surjective (reverse n k z a)
    rw [← hy, ← fourier_left]
    simp
  rw [e] at ha
  funext l
  have h := congrFun ha l
  simp only [Pi.smul_apply, smul_eq_mul, neg_one_mul] at h
  exact neg_eq_self.mp h

end Fourier.Young.Cut
