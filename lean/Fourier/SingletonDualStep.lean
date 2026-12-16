import Fourier.SingletonDual

/-!
# Reflection intertwines every elementary crossing

The two retained endpoints and every pending spectator are tracked
explicitly. The common bit at the old vertex is the same in both
pictures, so the width and height read from the paths obey the
single-cell reflection identity.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip Arbitrary BandKernel BandKernel.Transport DiagramWindow

variable {n k l : ℕ} {a b a' b' : Frontier} {c : Cell} {cs ds : List Cell} {s : Orientation}
    {fr : c ∉ cs} {ft : c.swap ∉ ds}

private theorem turn_step (f : Mirror a (c::cs) a' (c.swap::ds)) (g : Mirror b cs b' ds)
    (len : a.length = b.length) (h : k+1+(l+1) = a.length)
    (x : (grid s).Cut a (c::cs)) (y : (grid s).Cut b cs) (t : Step fr k x y) :
    Step ft l (f.labels s x) (g.labels s y) := by
  constructor
  · funext z
    exact congrFun t.tail ⟨z.val.swap,(g.table _).mp z.property⟩
  · intro i hi
    rw [f.shape,g.shape,← len]
    exact t.rest _ (by omega)

private theorem turn_face (f : Mirror a (c::cs) a' (c.swap::ds)) (g : Mirror b cs b' ds)
    (sw : SwapAt c a b k) (pos : k+1 = vertex n c)
    (ver : vertex n c + vertex n c.swap = a.length) (lo : 0 < vertex n c.swap)
    (x : (grid s).Cut a (c::cs)) (y : (grid s).Cut b cs) (t : Step fr k x y) :
    faceEntry n x y c = faceEntry n (f.labels s x) (g.labels s y) c.swap := by
  obtain ⟨_,kr,ks,aa⟩ := (input_iff (g := grid s) (c := c) rfl fr x.bits
    (x.shape k) (x.shape (k+1)) (x.shape (k+2))).mp
      ⟨x.link _ _ sw.first,x.link _ _ sw.second⟩
  obtain ⟨mg,rb,sb,ff⟩ := (output_iff (g := grid s) (c := c) rfl y.bits
    (y.shape k) (y.shape (k+1)) (y.shape (k+2))).mp
      ⟨y.link _ _ sw.newFirst,y.link _ _ sw.newSecond⟩
  have bal := mg.balance
  rw [t.tail] at aa
  have left := t.rest k (by omega)
  have right := t.rest (k+2) (by omega)
  rw [left] at aa kr
  rw [right] at ks
  have hh : (grid s).rowSize c y.bits ≤ 1 := Nat.sub_le _ _
  have hk : (grid s).colSize c y.bits ≤ 1 := Nat.sub_le _ _
  have bb : (y.shape (k+2)).card + (if (expose fr x.bits).1 then 1 else 0) =
      (x.shape (k+1)).card + (grid s).colSize c y.bits := by omega
  have cc : (y.shape (k+1)).card = (y.shape k).card+(grid s).colSize c y.bits := by omega
  have len := sw.length
  simp only [faceEntry,face,width,Face.coeff,f.shape,g.shape,f.booked,Prod.swap_swap,
    ← pos,Nat.add_sub_cancel,show a.length - vertex n c.swap = k+1 by omega,
    show b.length - vertex n c.swap = k+1 by omega,
    show a.length - (vertex n c.swap - 1) = k+2 by omega,
    show b.length - (vertex n c.swap + 1) = k by omega,
    left,right,booked_at fr,aa,bb,Nat.add_sub_cancel_left]
  exact cell_flip (s := s) kr ks rb sb hh hk aa bb cc ff

theorem mirror_kernel (f : Mirror a (c::cs) a' (c.swap::ds)) (g : Mirror b cs b' ds)
    (av : Reachable n a (c::cs)) (adj : Adjacent n c a b) (ft : c.swap ∉ ds)
    (x : (grid s).Cut a (c::cs)) (y : (grid s).Cut b cs) :
    kernel n [c] (ds := cs) x y =
      kernel n [c.swap] (ds := ds) (f.labels s x) (g.labels s y) := by
  have fr := (List.nodup_cons.mp av.distinct).1
  have ha := adj.positions.1
  have hb := (flip_adjacent av adj).positions.1
  have hv := (flip_vertex av).trans av.shuffle.2.2.symm
  have len := adj.perm.length_eq
  rw [one_kernel fr (Nat.sub_add_cancel ha),one_kernel ft (Nat.sub_add_cancel hb)]
  by_cases t : Step fr (vertex n c - 1) x y
  · rw [if_pos t,if_pos (turn_step (ft := ft) (l := vertex n c.swap - 1) f g len
      (by omega) x y t)]
    exact turn_face f g (location adj av.nodup) (Nat.sub_add_cancel ha) hv hb x y t
  · rw [if_neg t,if_neg]
    intro u
    have w := turn_step (ft := fr) (l := vertex n c - 1) (c := c.swap) f.symm g.symm
      (by rw [← f.length,← g.length,len]) (by rw [← f.length];omega) _ _ u
    change Step fr _ ((f.labels s).symm (f.labels s x)) ((g.labels s).symm (g.labels s y)) at w
    rw [Equiv.symm_apply_apply,Equiv.symm_apply_apply] at w
    exact t w


private theorem stage_sum (s : Orientation) (u : Adjacent n c a b)
    (nd : a.Nodup) (fr : c ∉ cs) (v : Space s a (c::cs)) (y : (grid s).Cut b cs) :
    stage s u nd fr v y = ∑ x, v x * kernel n [c] (ds := cs) x y := by
  have e : ∑ i, v i • (Pi.single i 1 : Space s a (c::cs)) = v := by
    ext i
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [← e,map_sum,Finset.sum_apply]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul,stage_entry]

theorem mirror_stage (f : Mirror a (c::cs) a' (c.swap::ds)) (g : Mirror b cs b' ds)
    (av : Reachable n a (c::cs)) (bv : Reachable n a' (c.swap::ds))
    (adj : Adjacent n c a b) (adj' : Adjacent n c.swap a' b')
    (v : Space s a (c::cs)) (w : Space s a' (c.swap::ds)) (e : ∀ x, v x = w (f.labels s x))
    (y : (grid s).Cut b cs) :
    stage s adj av.nodup (List.nodup_cons.mp av.distinct).1 v y =
    stage s adj' bv.nodup (List.nodup_cons.mp bv.distinct).1 w (g.labels s y) := by
  rw [stage_sum,stage_sum]
  refine Fintype.sum_equiv (f.labels s) _ _ fun x => ?_
  rw [e,mirror_kernel f g av adj (List.nodup_cons.mp bv.distinct).1]

end Fourier.RectangleSchedule.UnitGrid
