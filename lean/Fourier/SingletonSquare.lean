import Fourier.SingletonReachable

/-!
# Commuting two disjoint geometric crossings

The face formula for a decreasing column also applies to a pair of
independent corners in either order. Here the only excluded later
vertices are the first middle vertex and its right neighbor.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.UnitGrid.Arbitrary
open Geometry Edge DiagramWindow BandKernel.Transport Strip
variable {r n k : ℕ} {a b d e : Frontier} {c t : Cell} {cs ds es : List Cell} {g : Geometry}
    (opp : g.sign (row c.1) = dualSign (g.sign (col c.2)))

section Independent
variable (step' : SwapAt c a b k) (fresh' : c ∉ cs ++ ds)
  (u : g.ActiveSector a c (cs ++ ds) k)
  (P : (physicalTile u).Source) (Q : (physicalTile u).Target)
  (y : g.Cut d ds) (hk : k+1 = vertex r c)
  (down : ∀ t ∈ cs, vertex r t ≠ vertex r c ∧ vertex r t ≠ vertex r c+1)

include hk down in
theorem external_face {t : Cell} (ht : t ∈ cs) :
    face r (after step' opp fresh' u Q) y t =
      face r (before step' opp fresh' u P) y t := by
  have lt := down _ ht
  have shapes (i : ℕ) (hi : i ≠ k+1) :
      (after step' opp fresh' u Q).shape i = (before step' opp fresh' u P).shape i := by
    obtain ⟨x,z⟩ := exterior_shapes step' opp fresh' u P Q i hi
    exact z.trans x.symm
  obtain ⟨e₁,e₂⟩ := future_hits step' opp fresh' u P Q
  rw [face,face,width,width,shapes _ (show vertex r t ≠ k+1 by omega),
    shapes _ (show vertex r t - 1 ≠ k+1 by omega),e₂,← e₁,
    booked_tail fresh' _ (List.mem_append_left _ ht)]

include hk down in
theorem external_unchanged :
    Unchanged r cs (after step' opp fresh' u Q) y ↔
    Unchanged r (c::cs) (before step' opp fresh' u P) y ∧
      (signedOutgoing u.property (g.rowSize c u.val.bits) Q).val = y.shape (k+1) := by
  have shapes (i : ℕ) (hi : i ≠ k+1) :
      (after step' opp fresh' u Q).shape i = (before step' opp fresh' u P).shape i := by
    obtain ⟨x,z⟩ := exterior_shapes step' opp fresh' u P Q i hi
    exact z.trans x.symm
  have bits := (future_hits step' opp fresh' u P Q).2.trans
    (before_bits step' opp fresh' u P).symm
  constructor
  · intro h
    refine ⟨⟨fun v => ?_,fun i hi => ?_⟩,?_⟩
    · have he := h.bits v
      rw [bits] at he
      exact he
    · rw [← shapes _ (by rw [hk]; exact hi c List.mem_cons_self)]
      exact h.shape i (fun t ht => hi _ (List.mem_cons_of_mem _ ht))
    · rw [← after_middle step' opp fresh' u Q]
      exact h.shape _ (fun t ht => by rw [hk]; exact (down t ht).1.symm)
  · rintro ⟨h,he⟩
    refine ⟨fun v => ?_,fun i hi => ?_⟩
    · rw [bits]
      exact h.bits v
    · by_cases e : i = k+1
      · subst i
        rw [after_middle,he]
      rw [shapes i e]
      apply h.shape
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · rwa [← hk]
      · exact hi t ht


include hk down in
theorem external_step :
    (∑ Q, (physicalTile u).compressed Q P * kernel r cs (after step' opp fresh' u Q) y) =
       kernel r (c::cs) (before step' opp fresh' u P) y := by
  let x := before step' opp fresh' u P
  let w := (cs.map (faceEntry r x y)).prod
  have tail (Q : (physicalTile u).Target) :
      (cs.map (faceEntry r (after step' opp fresh' u Q) y)).prod = w := by
    apply congrArg List.prod
    apply List.map_congr_left
    intro t ht
    rw [faceEntry,faceEntry,external_face opp step' fresh' u P Q y hk down ht]
  simp only [kernel,external_unchanged opp step' fresh' u P _ y hk down,tail]
  by_cases equal : Unchanged r (c::cs) (before step' opp fresh' u P) y
  · simp only [equal,true_and,if_true,List.map_cons,List.prod_cons]
    rw [select_peak]
    have s := equal.shape (k+2) (by
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · omega
      · have := down _ ht
        omega)
    have hr : y.shape (k+2) = u.val.shape (k+2) :=
      s.symm.trans (before_left step' opp fresh' u P (by omega))
    rw [faceEntry,Face.coeff,face]
    dsimp only
    erw [before_width step' opp fresh' u P hk,← hk,Nat.add_sub_cancel,
      before_middle,before_left step' opp fresh' u P (show k ≠ k+1 by omega),hr]
    rfl
  · simp [equal]


end Independent
variable (s : Orientation)

abbrev Space (s : Orientation) (a : Frontier) (cs : List Cell) := (grid s).Cut a cs → ℂ

def stage (adj : Adjacent n c a b) (nd : a.Nodup) (fr : c ∉ cs) :
    Space s a (c::cs) ≃ₗ[ℂ] Space s b cs :=
  oneMap s (location adj nd) fr

def wire (a : Frontier) (pe : cs.Perm ds) : Space s a cs ≃ₗ[ℂ] Space s a ds :=
  renameSpace (orderEquiv (grid s) a pe)

theorem wire_comp (p : cs.Perm ds) (q : ds.Perm es) (v : Space s a cs) :
    wire s a q (wire s a p v) = wire s a (p.trans q) v := rfl

theorem wire_id (p : cs.Perm cs) (v : Space s a cs) : wire s a p v = v := rfl

theorem stage_entry (adj : Adjacent n c a b) (nd : a.Nodup) (fr : c ∉ cs)
    (x : (grid s).Cut a (c::cs)) (y : (grid s).Cut b cs) :
    stage s adj nd fr (Pi.single x 1) y = kernel n [c] (ds := cs) x y :=
  BandKernel.arbitrary_entry (location adj nd) rfl fr (Nat.sub_add_cancel adj.positions.1) x y

theorem double_entry (u : Adjacent n c a b) (v : Adjacent n t b d) (nd : a.Nodup)
    (fr : c ∉ t::ds) (ft : t ∉ ds)
    (dis : vertex n c + 1 < vertex n t ∨ vertex n t + 1 < vertex n c)
    (x : (grid s).Cut a (c::t::ds)) (y : (grid s).Cut d ds) :
    stage s v (u.perm.nodup_iff.mp nd) ft (stage s u nd fr (Pi.single x 1)) y =
      kernel n [c,t] (ds := ds) x y := by
  let W := stage s v (u.perm.nodup_iff.mp nd) ft
  let sw := location u nd
  let z := swap (g := grid s) sw rfl fr
  have down : ∀ i ∈ [t], vertex n i ≠ vertex n c ∧ vertex n i ≠ vertex n c+1 := by
    simp only [List.mem_singleton,forall_eq]
    omega
  obtain ⟨⟨h,P⟩,rfl⟩ := z.incoming.surjective x
  change W (z.layer (Pi.single (z.incoming ⟨h,P⟩) 1)) y = _
  rw [Split.layer_single,map_sum,Finset.sum_apply]
  refine Eq.trans ?_ (external_step (g := grid s) (cs := [t]) rfl sw fr h P y
    (Nat.sub_add_cancel u.positions.1) down)
  apply Finset.sum_congr rfl
  intro Q _
  rw [map_smul,Pi.smul_apply,smul_eq_mul]
  exact congrArg (_ * ·) (stage_entry s v (u.perm.nodup_iff.mp nd) ft
    (after (g := grid s) sw rfl fr h Q) y)

theorem kernel_relist (p : cs.Perm es) (q : ds.Perm es) {l z : List Cell} (sw : l.Perm z)
    (e : (l ++ cs).Perm (z ++ ds))
    (x : g.Cut a (l ++ cs)) (y : g.Cut b cs) :
    kernel n z (orderEquiv g a e x) (orderEquiv g b (p.trans q.symm) y) = kernel n l x y := by
  have eq : Unchanged n z (orderEquiv g a e x) (orderEquiv g b (p.trans q.symm) y) ↔
      Unchanged n l x y := by
    constructor
    · intro h
      refine ⟨fun t => h.bits ⟨t.val,q.mem_iff.mpr (p.mem_iff.mp t.property)⟩,
        fun i hi => h.shape i (fun t ht => hi _ (sw.mem_iff.mpr ht))⟩
    · intro h
      refine ⟨fun t => h.bits ⟨t.val,p.mem_iff.mpr (q.mem_iff.mp t.property)⟩,
        fun i hi => h.shape i (fun t ht => hi _ (sw.mem_iff.mp ht))⟩
  have hface : faceEntry n (orderEquiv g a e x) (orderEquiv g b (p.trans q.symm) y) =
      faceEntry n x y := by
    funext i
    simp only [faceEntry,face,width,orderEquiv,Equiv.coe_fn_mk,orderCut,order_booked]
  rw [kernel,kernel,eq,hface]
  exact if_congr Iff.rfl (sw.symm.map _).prod_eq rfl

theorem linear_sum {I O : Type} [Fintype I] (L : (I → ℂ) ≃ₗ[ℂ] (O → ℂ))
    (x : I → ℂ) (y : O) :
    L x y = ∑ i, L (Pi.single i 1) y * x i := by
  have e : ∑ i, x i • (Pi.single i 1 : I → ℂ) = x := by
    ext i
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [← e,map_sum,Finset.sum_apply]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul,mul_comm]

theorem wire_apply (p : cs.Perm ds) (v : Space s a cs) (x : (grid s).Cut a cs) :
    wire s a p v (orderEquiv _ _ p x) = v x :=
  congrArg v ((orderEquiv _ _ p).symm_apply_apply x)

theorem stage_wire (u : Adjacent n c a b) (nd : a.Nodup) (p : cs.Perm ds) (fr : c ∉ cs)
    (v : Space s a (c::cs)) :
    stage s u nd (mt p.mem_iff.mpr fr) (wire s a (p.cons c) v) =
      wire s b p (stage s u nd fr v) := by
  funext y
  obtain ⟨w,rfl⟩ := (orderEquiv _ _ p).surjective y
  rw [wire_apply,linear_sum,linear_sum,← Equiv.sum_comp (orderEquiv _ _ (p.cons c))]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [wire_apply,stage_entry,stage_entry]
  exact congrArg (· * v x)
    (kernel_relist (n := n) p (List.Perm.refl ds) (List.Perm.refl [c]) (p.cons c) x w)

theorem stage_swap (u : Adjacent n c a b) (v : Adjacent n t a d)
    (w : Adjacent n t b e) (z : Adjacent n c d e) (nd : a.Nodup) (ne : c ≠ t)
    (fr : c ∉ t::ds) (ft : t ∉ ds)
    (x : Space s a (c::t::ds)) :
    stage s w (u.perm.nodup_iff.mp nd) ft (stage s u nd fr x) =
      stage s z (v.perm.nodup_iff.mp nd) (fun h => fr (List.mem_cons_of_mem _ h))
       (stage s v nd (show t ∉ c::ds by simp [ne.symm,ft])
         (wire s a (List.Perm.swap _ _ _) x)) := by
  let sw : (c::t::ds).Perm (t::c::ds) := List.Perm.swap _ _ _
  rw [← LinearEquiv.trans_apply,← LinearEquiv.trans_apply]
  funext y
  rw [linear_sum,linear_sum]
  conv_rhs => rw [← Equiv.sum_comp (orderEquiv (grid s) a sw)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [wire_apply]
  apply congrArg (· * x i)
  simp only [LinearEquiv.trans_apply]
  rw [double_entry s u w _ _ _ (distinct u v ne),
    double_entry s v z _ _ _ (distinct v u ne.symm)]
  exact (kernel_relist (n := n) (List.Perm.refl ds) (List.Perm.refl ds)
    (List.Perm.swap t c []) sw i y).symm

def circuit (p : Route n a cs b) (nd : a.Nodup) (fr : (cs ++ ds).Nodup) :
    Space s a (cs ++ ds) ≃ₗ[ℂ] Space s b ds :=
  walkMap s (Classical.choice (walk p nd fr))

theorem circuit_cons (u : Adjacent n c a b) (p : Route n b cs d) (nd : a.Nodup)
    (fr : ((c::cs) ++ ds).Nodup) (v : Space s a ((c::cs) ++ ds)) :
    circuit s (.cons u p) nd fr v = circuit s p (u.perm.nodup_iff.mp nd)
      (List.nodup_cons.mp fr).2 (stage s u nd (List.nodup_cons.mp fr).1 v) := by
  let h := List.nodup_cons.mp fr
  let W := Classical.choice (walk p (u.perm.nodup_iff.mp nd) h.2)
  rw [circuit,Subsingleton.elim (Classical.choice (walk (.cons u p) nd fr))
    (.cons (location u nd) u.positions.1 h.1 W)]
  rfl

theorem circuit_nil (n : ℕ) (nd : a.Nodup) (fr : ds.Nodup) (v : Space s a ds) :
    circuit s (n := n) (.nil a) nd (ds := ds) fr v = v := by
  rw [circuit,Subsingleton.elim (Classical.choice (walk (n := n) (.nil a) nd (ds := ds) fr)) (.nil _)]
  rfl

end Fourier.RectangleSchedule.UnitGrid.Arbitrary
