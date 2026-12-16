import Fourier.OpenCancellation
import Fourier.SingletonRouting

/-!
# Moving the endpoint permutation to the outside of the shuffles

A routing coefficient is a sum over actual placement orders. We test
against arbitrary functions of the resulting permutation, so all signed
terms, including repeated assignments, are retained. With the reduced
mask fixed to the identity the resulting permutation fixes the valley
prefix and sends every remaining old row into the row block.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.SignedInduction DiagramWindow InputStrip
variable {m n k h i j M N t : ℕ}

theorem image_id (m : ℕ) : image (1 : GroupN m) = id := by
  funext i
  rw [image];split <;> rfl

theorem image_inj (m : ℕ) : Function.Injective (@image m) := by
  intro p q he
  exact Equiv.ext fun a => Fin.ext (by simpa only [image_at] using congrFun he a.val)

theorem image_lt (p : GroupN n) (h : i < n) : image p i < n := by
  rw [image,dif_pos h]
  exact Fin.isLt _

theorem image_ge (p : GroupN n) (h : n ≤ i) : image p i = i := by rw [image,dif_neg (by omega)]

theorem image_injective (p : GroupN n) : Function.Injective (image p) := by
  have h : Function.LeftInverse (image p⁻¹) (image p) := by
    intro t
    rw [← image_mul,inv_mul_cancel,image_id];rfl
  exact h.injective

def emptyMask (m k : ℕ) : Young.Cut.Mask m k := Young.Cut.readMask rfl 1

@[simp] theorem base_emptyMask (m k : ℕ) : Young.Cut.base (emptyMask m k) = 1 :=
  Young.Cut.base_readMask rfl _ (fun _ _ h _ => h)

def wire (a : Young.Cut.Mask m k) := image (Young.Cut.base a)

@[simp] theorem wire_emptyMask (m k : ℕ) : wire (emptyMask m k) = id := by
  rw [wire,base_emptyMask,image_id]

theorem wire_injective (m k : ℕ) : Function.Injective (@wire m k) :=
  (image_inj _).comp Young.Cut.base_injective

theorem wire_join {d l : ℕ} (eq : d = k+l) (a : Young.Cut.Mask (m+k) l) (b : Young.Cut.Mask m k) :
    wire (Young.Cut.spliceAt m eq (a,b)) = wire a ∘ wire b :=
  funext fun _ => image_join _ _ _

theorem wire_chain {d l : ℕ} (em : n = m+k) (ed : d = k+l)
    (a : Young.Cut.Mask n l) (b : Young.Cut.Mask m k) :
    wire (Young.Cut.chainJoin em ed (a,b)) = wire a ∘ wire b := by
  subst n;exact wire_join ed a b

/-- A permutation with its first block unchanged, all other old names
sent into the row block, and the public end left untouched. -/
structure Frame (m n M N : ℕ) (f : ℕ → ℕ) : Prop where
  fixed : ∀ i < m, f i = i
  placed : ∀ i, m ≤ i → i < M → n ≤ f i ∧ f i < N

theorem frame_zero (m n : ℕ) : Frame m n m n id :=
  ⟨fun _ _ => rfl,fun _ _ _ => by omega⟩

theorem Frame.join {A B : ℕ} {f g : ℕ → ℕ} (a : Frame m n M N f) (b : Frame n B N A g) (mn : m ≤ n) :
    Frame m B M A (g ∘ f) := by
  constructor
  · intro i hi
    rw [Function.comp_apply,a.fixed i hi,b.fixed]
    omega
  · intro i lo hi;exact b.placed _ (a.placed i lo hi).1 (a.placed i lo hi).2


theorem Frame.permute {f : ℕ → ℕ} (a : Frame m n M N f) (p : GroupN m)
    (inj : Function.Injective f) :
    f ∘ image p = image p ∘ f := by
  funext i
  simp only [Function.comp_apply]
  by_cases lo : i < m
  · rw [a.fixed _ (image_lt _ lo),a.fixed _ lo]
  have h : m ≤ f i := by
    by_contra! lt
    have := inj (a.fixed _ lt)
    omega
  rw [image_ge _ (by omega),image_ge _ h]

private theorem left_run {k h t : ℕ} (start : m ≤ n) (len : M = m+k)
    (p q : GroupN n) (v : GroupN t) (vt : t ≤ n)
    (placed : image p = image v ∘ image q) (u : Placement k h) :
    image (Placement.run start len p u) =
      image v ∘ image (Placement.run start len q u) := by
  let w := Stream.recast (Nat.add_sub_of_le vt) (Prefix.embed v (n-t))
  have eq : image w = image v := by
    funext i
    unfold w
    rw [image_recast,image_embed]
  have e : p = w * q := by
    apply image_inj n
    funext i
    rw [image_mul,eq,placed,Function.comp_apply]
  funext i
  rw [e,Placement.run,Stream.perm_mul_left,image_mul,image_embed,eq]
  rfl

private theorem next_frame {k h m₀ n₀ : ℕ} (start : m ≤ n) (len : M = m+k)
    (q : GroupN n) (u : Placement k h)
    (fr : Frame m₀ n₀ m n (image q)) (mm : m₀ ≤ m) (nn : n₀ ≤ n) :
    Frame m₀ n₀ M (n+h) (image (Placement.run start len q u)) := by
  let d := Placement.flow start len u
  have earlier (i : ℕ) (hi : i < m) :
      image (Placement.run start len q u) i = image q i := by
    let a : Fin n := ⟨i,hi.trans_le start⟩
    have h₀ : a.val < d.r 0 := by simpa [a,d,Placement.flow] using hi
    exact (image_at _ (a.castAdd h)).trans
      ((congrArg Fin.val (d.perm_prefix q a h₀ h le_rfl)).trans (image_at q a).symm)
  refine ⟨fun i hi => (earlier i (hi.trans_le mm)).trans (fr.fixed i hi),?_⟩
  intro i lo hi
  by_cases low : i < m
  · rw [earlier i low]
    have := fr.placed _ lo low
    omega
  have f := Placement.fits start len u
  let a : Fin k := ⟨i-m,by omega⟩
  let b : Fin (n+h) := ⟨i,by omega⟩
  have hb := Placement.old_image start len q u a b (by dsimp [a,b];omega)
  have e : image (Placement.run start len q u) i = n+(u.slot a).val :=
    (image_at _ b).trans (congrArg Fin.val hb)
  rw [e]
  have := (u.slot a).isLt
  omega

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Young.SignedInduction DiagramWindow InputStrip Edge Strip
open Young.SignedInduction.Stream (OldIncreasing)
variable {r q i j m n k : ℕ} {g : Geometry} (x : g.ColumnStart r q j)
  (s : g.Opposite r q) (hj : j < q)

theorem count_base (i : ℕ) : x.live.card ≤ x.count i := by
  induction i with
  | zero => rfl
  | succ i ih => rw [count];omega

theorem test_route (p : GroupN x.live.card) (inc : OldIncreasing (x.old 0).card p)
    (hi : i ≤ r) (F G : GroupN (x.count i) → ℂ)
    (eq : ∀ u v : GroupN (x.count i),
      OldIncreasing (x.old i).card u → OldIncreasing (x.old i).card v →
      UnitGrid.Frame (x.old 0).card x.live.card (x.old i).card (x.count i) (image v) →
      image u = image p ∘ image v → F u = G v) :
    x.route hj p i hi F = x.route hj 1 i hi G := by
  induction i with
  | zero =>
    refine eq p 1 inc (fun _ _ h _ => h) ?_ ?_
    · rw [image_id];exact frame_zero _ _
    · rw [image_id];rfl
  | succ i ih =>
    simp only [route,placements,Law.push]
    refine Finset.sum_congr rfl fun t _ => congrArg (_ * ·) ?_
    apply ih (Nat.le_of_lt hi)
    intro u v hu hv fr he
    exact eq _ _ (Placement.run_old_increasing _ _ _ _ hu)
      (Placement.run_old_increasing _ _ _ _ hv)
      (next_frame _ _ v t fr (x.old_le (Nat.le_of_lt hi)) (x.count_base i))
      (left_run _ _ u v p (x.count_base i) he t)

theorem route_linear {ι : Type} [Fintype ι] (p : GroupN x.live.card)
    (hi : i ≤ r) (F : ι → GroupN (x.count i) → ℂ) (c : ι → ℂ) :
    (∑ b, x.route hj p i hi (F b) * c b) =
      x.route hj p i hi (fun u => ∑ b, F b u * c b) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    simp only [route,placements,Law.push,Finset.sum_mul,mul_assoc]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [← Finset.mul_sum]
    exact congrArg (_ * ·) (ih (Nat.le_of_lt hi)
      (fun b u => F b (Placement.run _ _ u t)))

private theorem test_mask (e : n = m+k) (p : GroupN n)
    (inc : OldIncreasing m p) (d : Orientation) (F : (ℕ → ℕ) → ℂ) :
    (∑ b, (Young.Cut.assignment d (Young.Cut.readMask e p) b : ℂ) * F (wire b)) =
      ∑ τ : GroupN k, ((d.character τ / Real.sqrt (k.factorial : ℝ) : ℝ) : ℂ) *
        F (image p ∘ image ((Young.Cut.tailBand m k).embed τ)) := by
  simp only [Young.Cut.assignment,Complex.ofReal_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun τ _ => ?_
  rw [Fintype.sum_eq_single (Young.Cut.rename ((Young.Cut.tailBand m k).embed τ)
    (Young.Cut.readMask e p))]
  · rw [if_pos rfl,wire,Young.Cut.base_rename (Young.Cut.tail_fixed τ),
      Young.Cut.base_readMask _ _ inc]
    congr 2
    funext i
    rw [image_mul,image_recast];rfl
  · intro b ne
    rw [if_neg (Ne.symm ne),Complex.ofReal_zero,zero_mul]


private theorem frame_tail {u v : ℕ} {f : ℕ → ℕ}
    (fr : UnitGrid.Frame u v m (m+k) f) (um : u ≤ m) (τ : GroupN k) :
    UnitGrid.Frame u v m (m+k) (f ∘ image ((Young.Cut.tailBand m k).embed τ)) := by
  have eq (i : ℕ) (hi : i < m) :
      image ((Young.Cut.tailBand m k).embed τ) i = i :=
    (image_at _ ((⟨i,hi⟩ : Fin m).castAdd k)).trans (congrArg Fin.val
      (Young.Cut.tail_fixed τ ⟨i,hi⟩))
  exact ⟨fun i hi => by rw [Function.comp_apply,eq i (hi.trans_le um),fr.fixed _ hi],
    fun i lo hi => by rw [Function.comp_apply,eq _ hi]; exact fr.placed _ lo hi⟩

theorem test_place (p : GroupN x.live.card) (inc : OldIncreasing (x.old 0).card p)
    (F G : (ℕ → ℕ) → ℂ)
    (eq : ∀ f, Function.Injective f →
      UnitGrid.Frame (x.old 0).card x.live.card (x.old r).card
        ((x.old r).card + g.capacity (col j)) f → F (image p ∘ f) = G f) :
    (∑ b, x.place s hj p b * F (wire b)) = ∑ b, x.place s hj 1 b * G (wire b) := by
  unfold place Law.mask
  rw [route_linear,route_linear]
  apply x.test_route hj p inc le_rfl
  intro u v hu hv fr he
  rw [test_mask _ _ hu,test_mask _ _ hv]
  have fr' := Eq.mp (congrArg (fun d => UnitGrid.Frame (x.old 0).card x.live.card
    (x.old r).card d (image v)) (x.length_eq s hj)) fr
  refine Finset.sum_congr rfl fun τ _ => congrArg (_ * ·) ?_
  rw [he]
  exact eq _ ((image_injective _).comp (image_injective _))
    (frame_tail fr' (x.old_le le_rfl) τ)

theorem test_shuffle (a : Young.Cut.Mask (x.old 0).card x.widthOld)
    (F G : (ℕ → ℕ) → ℂ)
    (eq : ∀ f, Function.Injective f →
      UnitGrid.Frame (x.old 0).card x.live.card (x.old r).card
        ((x.old r).card + g.capacity (col j)) f → F (wire a ∘ f) = G f) :
    (∑ b, x.shuffle s hj a b * F (wire b)) =
      ∑ b, x.shuffle s hj (emptyMask _ _) b * G (wire b) := by
  let e := (x.widthOld_eq hj).symm
  let p := Stream.recast e (Young.Cut.base a)
  have inc : OldIncreasing (x.old 0).card p := (Young.Cut.base_old_increasing a).recast e
  have iden : Stream.recast e (Young.Cut.base (emptyMask _ _)) = 1 := by
    apply image_inj
    funext i
    rw [image_recast,base_emptyMask,image_id,image_id]
  simp only [shuffle,iden,div_mul_eq_mul_div,← Finset.sum_div]
  refine congrArg (· / _) (x.test_place s hj p inc F G ?_)
  intro f inj fr
  have h : image p = wire a := funext fun _ => image_recast _ _ _
  rw [h]
  exact eq f inj fr

end Fourier.RectangleSchedule.Geometry.ColumnStart

namespace Fourier.RectangleSchedule.Geometry.ColumnStart
open UnitGrid Young Edge

variable {m n k r q j : ℕ} {g : Geometry} (x : g.ColumnStart r q j)
  (s : g.Opposite r q) (hj : j < q)

private theorem rebase_sum (e : m = n) (v : Young.Cut.Mask m k → ℂ)
    (F : (ℕ → ℕ) → ℂ) :
    (∑ b, rebase e v b * F (wire b)) = ∑ b, v b * F (wire b) := by subst n;rfl

theorem test_at {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live)
    (a : Young.Cut.Mask K.card (R.card - K.card)) (F G : (ℕ → ℕ) → ℂ)
    (eq : ∀ f, Function.Injective f →
      UnitGrid.Frame K.card R.card (g.rank j) (g.rank (j+1)) f → F (wire a ∘ f) = G f) :
    (∑ b, x.shuffleAt s hj ek er a b * F (wire b)) =
      ∑ b, x.shuffleAt s hj ek er (emptyMask _ _) b * G (wire b) := by
  subst K R
  simp only [shuffleAt,rebase_sum]
  apply x.test_shuffle s hj
  intro f inj fr
  apply eq f inj
  rw [rank,← x.rank_eq hj]
  exact fr

end Fourier.RectangleSchedule.Geometry.ColumnStart

namespace Fourier.RectangleSchedule.Geometry.Inbound
open UnitGrid Young Young.SignedInduction Edge
variable {r q j : ℕ} {g : Geometry}
  (s : g.Opposite r q) (x : g.OpenInput r q)

/-- A frame from the current seam to the right endpoint. -/
abbrev Across (j : ℕ) (f : ℕ → ℕ) :=
  UnitGrid.Frame (chain x j).card g.right.card (g.rank j) (g.rank q) f

theorem end_across : Across x q id := by
  rw [Across,final]
  exact ⟨fun _ _ => rfl,fun i lo hi => ⟨lo,hi⟩⟩

private theorem at_end (y : g.Seam r q q) (h : Fits x y)
    (a : Short x q) (F : (ℕ → ℕ) → ℂ) :
    (∑ b, scatter s x y h a b * F (wire b)) = F id := by
  have aux {l k : ℕ} (e : k = 0) :
      (∑ b : Young.Cut.Mask l k, F (wire b)) = F id := by
    subst k
    change (∑ _ : Unit, F (image (1 : GroupN l))) = F id
    simp [image_id]
  have one (b) : scatter s x y h a b = 1 := by rw [scatter,dif_neg (lt_irrefl q)]
  simp only [one,one_mul]
  exact aux (g.rest_end q)

private theorem test_head {j : ℕ} (hj : j < q) (y : g.Seam r q j) (h : Fits x y)
    (a : Short x (j+1)) (b : Part x j) (F : (ℕ → ℕ) → ℂ) :
    (∑ u, scatter s x y h (combine x hj (a,b)) u * F (wire u)) =
      ∑ d, atom s x hj y h b d *
        ∑ c, scatter s x _ (h.next s hj) a c * F (wire c ∘ wire d) := by
  rw [← Equiv.sum_comp (g.joinMask hj),Fintype.sum_prod_type,Finset.sum_comm]
  have hw (u : g.Pending q (j+1)) (v : g.Slots j) :
      wire (g.joinMask hj (u,v)) = wire u ∘ wire v := wire_join _ _ _
  simp only [scatter_step,Finset.mul_sum,mul_assoc,hw]


theorem combine_empty (hj : j < q) :
    combine x hj (emptyMask _ _,emptyMask _ _) = emptyMask _ _ := by
  apply wire_injective
  rw [combine,wire_chain,wire_emptyMask,wire_emptyMask,wire_emptyMask]
  rfl

theorem test_scatter {j : ℕ} (hj : j ≤ q) (y : g.Seam r q j) (h : Fits x y)
    (a : Short x j) (F G : (ℕ → ℕ) → ℂ)
    (eq : ∀ f, Function.Injective f → Across x j f → F (wire a ∘ f) = G f) :
    (∑ b, scatter s x y h a b * F (wire b)) =
      ∑ b, scatter s x y h (emptyMask _ _) b * G (wire b) := by
  rcases hj.eq_or_lt with e | lt
  · subst j
    rw [at_end,at_end]
    have he : wire a = id := funext fun _ => image_end (by rw [left,final];omega)
    simpa only [he,Function.id_comp] using eq id Function.injective_id (end_across x)
  obtain ⟨⟨c,d⟩,rfl⟩ := (combine x lt).surjective a
  rw [← combine_empty x lt,test_head,test_head]
  let f := fun u => ∑ p, scatter s x _ (h.next s lt) c p * F (wire p ∘ u)
  let w := fun u => ∑ p, scatter s x _ (h.next s lt) (emptyMask _ _) p * G (wire p ∘ u)
  refine (g.openSeam r lt y).test_at s lt (h.low lt) (h.high lt) d f w ?_
  intro u iu fr
  refine test_scatter lt _ (h.next s lt) c
    (fun v => F (v ∘ (wire d ∘ u))) (fun v => G (v ∘ u)) ?_
  intro v iv fv
  have cm : v ∘ wire d = wire d ∘ v := by
    have a := UnitGrid.Frame.permute fv
      (Stream.recast (advance x lt).symm (Young.Cut.base d)) iv
    have e : image (Stream.recast (advance x lt).symm (Young.Cut.base d)) = wire d :=
      funext fun _ => image_recast _ _ _
    rwa [e] at a
  have h' := eq (v ∘ u) (iv.comp iu) (fr.join fv (mono x (Nat.le_succ _) lt))
  rw [combine,wire_chain] at h'
  exact (congrArg F (show (wire c ∘ v) ∘ (wire d ∘ u) =
    (wire c ∘ wire d) ∘ (v ∘ u) by
      change wire c ∘ ((v ∘ wire d) ∘ u) = _
      rw [cm];rfl)).trans h'
termination_by q-j
decreasing_by omega


/-- The coherent matching assignment before any endpoint permutation.
It contains only placements, characters and factorials. -/
def assignment : g.Pending q 0 → ℂ := routing s x (emptyMask _ _)

theorem assignment_frame (b : g.Pending q 0) (nz : assignment s x b ≠ 0) :
    Across x 0 (wire b) := by
  by_contra bad
  let F := fun f : ℕ → ℕ => if f = wire b then (1:ℂ) else 0
  have h := test_scatter s x (Nat.zero_le q) _ (initialFits x) (emptyMask _ _)
    F (fun _ => 0) (by
      intro f _ fr
      rw [wire_emptyMask,Function.id_comp]
      exact if_neg fun e : f = wire b => bad (e ▸ fr))
  apply nz
  simpa [F,assignment,routing,(wire_injective _ _).eq_iff,mul_ite] using h

/-- Evaluate the full router by first sampling the endpoint-independent
matching assignment and then multiplying by the old mask on the left. -/
theorem routing_test (a : Short x 0) (F : (ℕ → ℕ) → ℂ) :
    (∑ b, routing s x a b * F (wire b)) =
      ∑ b, assignment s x b * F (wire a ∘ wire b) :=
  test_scatter s x (Nat.zero_le q) _ (initialFits x) a F
    (fun f => F (wire a ∘ f)) (fun _ _ _ => rfl)

theorem routing_delta (a : Short x 0) (b : g.Pending q 0) :
    routing s x a b =
      ∑ c, if wire a ∘ wire c = wire b then assignment s x c else 0 := by
  have h := routing_test s x a (fun f => if f = wire b then (1:ℂ) else 0)
  simpa [(wire_injective _ _).eq_iff,mul_ite] using h

end Fourier.RectangleSchedule.Geometry.Inbound
